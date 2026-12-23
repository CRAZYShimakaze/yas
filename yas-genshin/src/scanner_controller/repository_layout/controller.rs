use std::cell::RefCell;
use std::ops::Coroutine;
use std::rc::Rc;
use std::time::SystemTime;

use anyhow::{anyhow, Result};
use clap::{ArgMatches, FromArgMatches};
use image::RgbImage;
use log::{error, info};

use yas::capture::{Capturer, GenericCapturer};
use yas::game_info::GameInfo;
use yas::positioning::{Pos, Size};
use yas::system_control::SystemControl;
use yas::utils;
use yas::window_info::{FromWindowInfoRepository, WindowInfoRepository};

use crate::scanner_controller::repository_layout::{GenshinRepositoryScanControllerWindowInfo, GenshinRepositoryScannerLogicConfig, ScrollResult};

pub struct GenshinRepositoryScanController {
    // to detect whether an item changes
    pool: f64,

    initial_color: image::Rgb<u8>,

    // for scrolls
    scrolled_rows: u32,
    avg_scroll_one_row: f64,

    avg_switch_time: f64,
    scanned_count: usize,

    game_info: GameInfo,

    // row and column in one page
    row: usize,
    col: usize,

    config: GenshinRepositoryScannerLogicConfig,
    window_info: GenshinRepositoryScanControllerWindowInfo,
    system_control: SystemControl,
    capturer: Rc<dyn Capturer<RgbImage>>,

    // artifact panel have different layout
    is_artifact: bool,
}

fn calc_pool(row: &[u8]) -> f32 {
    let len = row.len() / 3;
    let mut pool: f32 = 0.0;

    for i in 0..len {
        pool += row[i * 3] as f32;
    }
    pool
}

fn get_capturer() -> Result<Rc<dyn Capturer<RgbImage>>> {
    Ok(Rc::new(GenericCapturer::new()?))
}

fn color_distance(c1: &image::Rgb<u8>, c2: &image::Rgb<u8>) -> usize {
    let x = c1.0[0] as i32 - c2.0[0] as i32;
    let y = c1.0[1] as i32 - c2.0[1] as i32;
    let z = c1.0[2] as i32 - c2.0[2] as i32;
    (x * x + y * y + z * z) as usize
}

// constructor
impl GenshinRepositoryScanController {
    pub fn new(
        window_info_repo: &WindowInfoRepository,
        config: GenshinRepositoryScannerLogicConfig,
        game_info: GameInfo,
        is_artifact: bool,
    ) -> Result<Self> {
        let window_info = GenshinRepositoryScanControllerWindowInfo::from_window_info_repository(
            game_info.window.to_rect_usize().size(),
            game_info.ui,
            game_info.platform,
            window_info_repo,
        )?;
        let row = window_info.genshin_repository_item_row;
        let col = window_info.genshin_repository_item_col;

        Ok(GenshinRepositoryScanController {
            system_control: SystemControl::new(),

            row: row as usize,
            col: col as usize,

            window_info,
            config,

            pool: 0.0,

            initial_color: image::Rgb([0, 0, 0]),

            scrolled_rows: 0,
            avg_scroll_one_row: 0.0,

            avg_switch_time: 0.0,
            // scanned_count: 0,

            game_info,
            scanned_count: 0,

            capturer: get_capturer()?,

            is_artifact,
        })
    }

    pub fn from_arg_matches(
        window_info_repo: &WindowInfoRepository,
        arg_matches: &ArgMatches,
        game_info: GameInfo,
        is_artifact: bool,
    ) -> Result<Self> {
        Self::new(
            window_info_repo,
            GenshinRepositoryScannerLogicConfig::from_arg_matches(arg_matches)?,
            game_info,
            is_artifact,
        )
    }
}

pub enum ReturnResult {
    Interrupted,
    Finished,
}

impl GenshinRepositoryScanController {
    fn capture_page(&self) -> Result<super::page::Page> {
        let w = &self.window_info;
        let mut origin = w.scan_margin_pos;
        if self.is_artifact { origin = origin + w.artifact_panel_offset; }
        let size = w.item_size;
        let dx = size.width + w.item_gap_size.width;
        let dy = size.height + w.item_gap_size.height;
        let rect = yas::positioning::Rect {
            left: origin.x as i32,
            top: origin.y as i32,
            width: (dx * (self.col - 1) as f64 + size.width).ceil() as i32,
            height: (dy * (self.row - 1) as f64 + size.height).ceil() as i32,
        };
        let im = self.capturer.capture_relative_to(rect, self.game_info.window.origin())?;
        Ok(super::page::Page::sample(&im, self.row, self.col,
            (size.width, size.height), (dx, dy)))
    }

    // Yield the actual first visible row for the lock-state capture on each page.
    pub fn get_generator(object: Rc<RefCell<GenshinRepositoryScanController>>, item_count: usize)
        -> impl Coroutine<Yield=Option<usize>, Return=Result<ReturnResult>> {
        #[coroutine] move || {
            let (rows, cols) = (object.borrow().row, object.borrow().col);
            anyhow::ensure!(rows > 0 && cols > 0, "无效的背包布局");
            info!("扫描上限 {} 件，按当前筛选列表自动检测底部", item_count);
            if item_count == 0 { return Ok(ReturnResult::Finished); }
            object.borrow_mut().move_to(0, 0);
            #[cfg(target_os = "macos")]
            utils::sleep(20);
            object.borrow_mut().system_control.mouse_click()?;
            utils::sleep(1000);
            object.borrow_mut().sample_initial_color()?;
            let mut page = object.borrow().capture_page()?;
            let mut first = 0;
            let mut scanned = 0;
            let mut scanned_rows = 0;
            loop {
                let mut occupied = page.occupied();
                if occupied < rows * cols {
                    utils::sleep(160);
                    page = object.borrow().capture_page()?;
                    occupied = occupied.max(page.occupied());
                }
                for slot in first..occupied {
                    if utils::is_rmb_down() { return Ok(ReturnResult::Interrupted); }
                    object.borrow_mut().move_to(slot / cols, slot % cols);
                    object.borrow_mut().system_control.mouse_click()?;
                    #[cfg(target_os = "macos")]
                    utils::sleep(20);
                    let _ = object.borrow_mut().wait_until_switched();
                    yield (slot == first).then_some(first / cols);
                    scanned += 1;
                    object.borrow_mut().scanned_count = scanned;
                    if scanned >= item_count { return Ok(ReturnResult::Finished); }
                    if slot % cols == cols - 1 {
                        scanned_rows += 1;
                        if scanned_rows >= object.borrow().config.max_row as usize {
                            return Ok(ReturnResult::Finished);
                        }
                    }
                }
                if occupied < rows * cols {
                    info!("检测到筛选列表末尾空格，已扫描 {} 件", scanned);
                    break;
                }
                if utils::is_rmb_down() { return Ok(ReturnResult::Interrupted); }
                let scroll = (item_count - scanned).div_ceil(cols).min(rows);
                let before = object.borrow().capture_page()?;
                match object.borrow_mut().scroll_rows(scroll as i32) {
                    ScrollResult::Interrupt => return Ok(ReturnResult::Interrupted),
                    ScrollResult::Failed => return Err(anyhow!("翻页截图失败")),
                    _ => (),
                }
                utils::sleep(180);
                page = object.borrow().capture_page()?;
                let mut overlap = before.overlap(&page);
                if overlap == rows {
                    // A delayed frame is not evidence that the inventory has ended.
                    utils::sleep(350);
                    page = object.borrow().capture_page()?;
                    overlap = before.overlap(&page);
                    if overlap == rows {
                        info!("翻页后列表持续未移动，已到底或滚动受阻，停止于第 {} 件", scanned);
                        break;
                    }
                }
                first = overlap * cols;
                if overlap > 0 { info!("翻页重叠 {} 行，跳过已扫描的格子", overlap); }
            }
            Ok(ReturnResult::Finished)
        }
    }

    pub fn get_flag_color(&self) -> Result<image::Rgb<u8>> {
        let mut pos_f64 = Pos {
            x: self.window_info.flag_pos.x + self.game_info.window.left as f64,
            y: self.window_info.flag_pos.y + self.game_info.window.top as f64,
        };
        if self.is_artifact {
            pos_f64.x += self.window_info.artifact_panel_offset.width;
            pos_f64.y += self.window_info.artifact_panel_offset.height;
        }
        let pos_i32 = Pos {
            x: pos_f64.x as i32,
            y: pos_f64.y as i32,
        };
        self.capturer.capture_color(pos_i32)
    }

    #[inline(always)]
    pub fn sample_initial_color(&mut self) -> Result<()> {
        self.initial_color = self.get_flag_color()?;
        anyhow::Ok(())
    }

    pub fn align_row(&mut self) {
        for _ in 0..10 {
            let color = match self.get_flag_color() {
                Ok(color) => color,
                Err(_) => return,
            };

            if color_distance(&self.initial_color, &color) > 10 {
                self.mouse_scroll(1, false);
                utils::sleep(self.config.scroll_delay.try_into().unwrap());
            } else {
                break;
            }
        }
    }

    pub fn confirm_selection(&mut self) -> Result<()> {
        if !utils::is_rmb_down() {
            self.system_control.mouse_click()?;
        }
        Ok(())
    }

    pub fn move_to(&mut self, row: usize, col: usize) {
        let (row, col) = (row as u32, col as u32);
        let origin = self.game_info.window.to_rect_f64().origin();

        let gap = self.window_info.item_gap_size;
        let mut margin = self.window_info.scan_margin_pos;
        let size = self.window_info.item_size;
        if self.is_artifact {
            margin = margin + self.window_info.artifact_panel_offset;
        }

        let left = origin.x + margin.x + (gap.width + size.width) * (col as f64) + size.width / 2.0;
        let top = origin.y + margin.y + (gap.height + size.height) * (row as f64) + size.height / 4.0;

        self.system_control.mouse_move_to(left as i32, top as i32).unwrap();

        #[cfg(target_os = "macos")]
        utils::sleep(20);
    }

    pub fn scroll_one_row(&mut self) -> ScrollResult {
        let mut state = 0;
        let mut count = 0;
        let max_scroll = 25;

        while count < max_scroll {
            if utils::is_rmb_down() {
                return ScrollResult::Interrupt;
            }

            let _ = self.system_control.mouse_scroll(1, false);

            // self.mouse_scroll(1, count < 1);

            utils::sleep(self.config.scroll_delay.try_into().unwrap());
            count += 1;

            let color = match self.get_flag_color() {
                Ok(color) => color,
                Err(_) => return ScrollResult::Failed,
            };

            if state == 0 && color_distance(&self.initial_color, &color) > 10 {
                state = 1;
            } else if state == 1 && color_distance(&self.initial_color, &color) <= 10 {
                self.update_avg_row(count);
                return ScrollResult::Success;
            }
        }

        ScrollResult::TimeLimitExceeded
    }

    pub fn scroll_rows(&mut self, count: i32) -> ScrollResult {
        if cfg!(not(target_os = "macos")) && self.scrolled_rows >= 5 {
            let length = self.estimate_scroll_length(count);

            for _ in 0..length {
                if utils::is_rmb_down() { return ScrollResult::Interrupt; }
                // todo remove unwrap
                self.system_control.mouse_scroll(1, false).unwrap();
            }

            // self.mouse_scroll(length, false);

            utils::sleep(self.config.scroll_delay.try_into().unwrap());

            self.align_row();
            return ScrollResult::Skip;
        }

        for _ in 0..count {
            match self.scroll_one_row() {
                ScrollResult::Success | ScrollResult::Skip => continue,
                ScrollResult::Interrupt => return ScrollResult::Interrupt,
                v => {
                    error!("Scrolling failed: {:?}", v);
                    return v;
                }
            }
        }

        ScrollResult::Success
    }

    pub fn wait_until_switched(&mut self) -> Result<()> {
        if self.game_info.is_cloud {
            utils::sleep(self.config.cloud_wait_switch_item.try_into()?);
            return anyhow::Ok(());
        }

        let now = SystemTime::now();

        let mut consecutive_time = 0;
        let mut diff_flag = false;
        while now.elapsed().unwrap().as_millis() < self.config.max_wait_switch_item as u128 {
            let im = self.capturer.capture_relative_to(
                self.window_info.pool_rect.to_rect_i32(),
                self.game_info.window.origin(),
            )?;

            let pool = calc_pool(im.as_raw()) as f64;

            if (pool - self.pool).abs() > 0.000001 {
                self.pool = pool;
                diff_flag = true;
                consecutive_time = 0;
            } else if diff_flag {
                consecutive_time += 1;
                if consecutive_time == 1 {
                    self.avg_switch_time = (self.avg_switch_time * self.scanned_count as f64
                        + now.elapsed().unwrap().as_millis() as f64)
                        / (self.scanned_count as f64 + 1.0);
                    self.scanned_count += 1;
                    return anyhow::Ok(());
                }
            }
        }

        Err(anyhow!("Wait until switched failed"))
    }

    #[inline(always)]
    pub fn mouse_scroll(&mut self, length: i32, try_find: bool) {
        #[cfg(windows)]
        self.system_control.mouse_scroll(length, try_find).unwrap();

        #[cfg(target_os = "linux")]
        self.system_control.mouse_scroll(length, try_find).unwrap();

        #[cfg(target_os = "macos")]
        {
            match self.game_info.ui {
                crate::common::UI::Desktop => {
                    self.system_control.mouse_scroll(length);
                    utils::sleep(20);
                }
                crate::common::UI::Mobile => {
                    if try_find {
                        self.system_control.mac_scroll_fast(length);
                    } else {
                        self.system_control.mac_scroll_slow(length);
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn update_avg_row(&mut self, count: i32) {
        let current = self.avg_scroll_one_row * self.scrolled_rows as f64 + count as f64;
        self.scrolled_rows += 1;
        self.avg_scroll_one_row = current / self.scrolled_rows as f64;

        info!(
            "avg scroll one row: {} ({})",
            self.avg_scroll_one_row, self.scrolled_rows
        );
    }

    #[inline(always)]
    fn estimate_scroll_length(&self, count: i32) -> i32 {
        ((self.avg_scroll_one_row * count as f64 - 2.0).round() as i32).max(0)
    }
}
