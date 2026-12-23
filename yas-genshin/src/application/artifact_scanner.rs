use anyhow::Result;
use anyhow::anyhow;
use clap::{command, ArgMatches, Args};
use log::info;

use yas::export::{AssetEmitter, ExportAssets};
use yas::game_info::{GameInfo, GameInfoBuilder};
use yas::window_info::{load_window_info_repo, WindowInfoRepository};

use crate::artifact::GenshinArtifact;
use crate::export::artifact::{ExportArtifactConfig, GenshinArtifactExporter};
use crate::scanner::{GenshinArtifactScanner, GenshinArtifactScannerConfig};
use crate::scanner_controller::repository_layout::GenshinRepositoryScannerLogicConfig;

pub struct ArtifactScannerApplication {
    arg_matches: ArgMatches,
}

impl ArtifactScannerApplication {
    pub fn new(matches: ArgMatches) -> Self {
        ArtifactScannerApplication {
            arg_matches: matches
        }
    }

    pub fn build_command() -> clap::Command {
        let mut cmd = command!();
        cmd = <ExportArtifactConfig as Args>::augment_args_for_update(cmd);
        cmd = <GenshinArtifactScannerConfig as Args>::augment_args_for_update(cmd);
        cmd = <GenshinRepositoryScannerLogicConfig as Args>::augment_args_for_update(cmd);
        cmd
    }

    fn get_window_info_repository() -> WindowInfoRepository {
        load_window_info_repo!(
            "../../window_info/windows1366x768.json",
            "../../window_info/windows1024x768.json",
            "../../window_info/windows1600x900.json",
            "../../window_info/windows1280x960.json",
            "../../window_info/windows1440x900.json",
            "../../window_info/windows2100x900.json",
            "../../window_info/windows2560x1440.json",
            "../../window_info/windows3440x1440.json",
            "../../window_info/windows3840x2160.json",
        )
    }

    // fn init() {
    //     env_logger::Builder::new()
    //         .filter_level(log::LevelFilter::Info)
    //         .init();
    // }

    fn get_game_info() -> Result<GameInfo> {
        let game_info = GameInfoBuilder::new()
            .add_local_window_name("原神")
            .add_local_window_name("Genshin Impact")
            .add_cloud_window_name("云·原神")
            .build();
        game_info
    }
}

impl ArtifactScannerApplication {
    pub fn run(&self) -> Result<()> {
        let arg_matches = &self.arg_matches;
        let window_info_repository = Self::get_window_info_repository();
        let game_info = Self::get_game_info()?;

        info!("window: {:?}", game_info.window);
        info!("ui: {:?}", game_info.ui);
        info!("cloud: {}", game_info.is_cloud);
        info!("resolution family: {:?}", game_info.resolution_family);

        #[cfg(target_os = "windows")]
        {
            // assure admin
            if !yas::utils::is_admin() {
                return Err(anyhow!("请使用管理员运行"));
            }
        }

        let mut scanner = GenshinArtifactScanner::from_arg_matches(
            &window_info_repository,
            arg_matches,
            game_info.clone()
        )?;

        let result = scanner.scan()?;
        let artifacts = result
            .iter()
            .flat_map(GenshinArtifact::try_from)
            .collect::<Vec<_>>();

        let exporter = GenshinArtifactExporter::new(arg_matches, &artifacts)?;
        let mut export_assets = ExportAssets::new();
        exporter.emit(&mut export_assets);

        let stats = export_assets.save();
        info!("保存结果：");
        let table = format!("{}", stats);
        // print multiline
        for line in table.lines() {
            info!("{}", line);
        }
        info!("识别结束，有效圣遗物 {} 件，转换失败 {} 件。", artifacts.len(), result.len() - artifacts.len());

        Ok(())
    }
}

#[test]
fn good_level_20_command() {
    use clap::FromArgMatches;
    use crate::export::artifact::GenshinArtifactExportFormat;
    let args = ArtifactScannerApplication::build_command()
        .try_get_matches_from(["yas_artifact", "-f", "good", "--min-level", "20"])
        .unwrap();
    let scan = GenshinArtifactScannerConfig::from_arg_matches(&args).unwrap();
    let export = ExportArtifactConfig::from_arg_matches(&args).unwrap();
    assert_eq!(scan.min_level, 20);
    assert_eq!(export.format, GenshinArtifactExportFormat::Good);
}
