//! The Zed side of Marmelade support.
//!
//! Highlighting needs no code -- it is the grammar and the queries. This exists to
//! point Zed at the language server, and to present its completions. The server finds
//! the standard library by itself.

use std::{fs, path::Path};
use zed_extension_api::{
    self as zed,
    lsp::{Completion, CompletionKind},
    serde_json,
    settings::LspSettings,
    Architecture, CodeLabel, CodeLabelSpan, DownloadedFileType, GithubReleaseOptions,
    LanguageServerId, LanguageServerInstallationStatus, Os, Result, Worktree,
};

struct Marmelade;

/// The server's key in Zed's settings, as named in `extension.toml`.
const SERVER: &str = "lady-lsp";

/// The Marmelade toolchain's command, and what makes it a language server.
const TOOLCHAIN: &str = "lady";
const SERVE: &str = "lsp";

/// Where releases of the toolchain are published.
const REPOSITORY: &str = "pandemonium/marmelade";

/// Downloads go into directories named by this and the version, in the directory Zed
/// gives the extension to work in.
const DOWNLOAD: &str = "lady-";

impl zed::Extension for Marmelade {
    fn new() -> Self {
        Self
    }

    fn language_server_command(
        &mut self,
        id: &LanguageServerId,
        worktree: &Worktree,
    ) -> Result<zed::Command> {
        // Deliberately not looked for inside the worktree: that would run a binary out
        // of whatever folder happens to be open. A project that wants its own server
        // says so in `.zed/settings.json`, which Zed asks the user to trust first.
        let binary = settings(id, worktree).and_then(|settings| settings.binary);
        let (path, arguments) = binary
            .map(|binary| (binary.path, binary.arguments))
            .unwrap_or_default();

        match path {
            Some(command) => Ok(zed::Command {
                command,
                args: arguments.unwrap_or_default(),
                env: Vec::new(),
            }),
            None => Ok(zed::Command {
                command: match worktree.which(TOOLCHAIN) {
                    Some(installed) => installed,
                    None => downloaded(id).map_err(|error| {
                        format!(
                            "`{TOOLCHAIN}` is not on PATH, and downloading it failed: {error}. \
                             Install the Marmelade toolchain \
                             (https://github.com/{REPOSITORY}), or set \
                             `\"lsp\": {{ \"{SERVER}\": {{ \"binary\": \
                             {{ \"path\": \"…\" }} }} }}` in your Zed settings."
                        )
                    })?,
                },
                args: arguments.unwrap_or_else(|| vec![SERVE.to_owned()]),
                env: Vec::new(),
            }),
        }
    }

    fn language_server_initialization_options(
        &mut self,
        id: &LanguageServerId,
        worktree: &Worktree,
    ) -> Result<Option<serde_json::Value>> {
        Ok(settings(id, worktree).and_then(|settings| settings.initialization_options))
    }

    fn label_for_completion(
        &self,
        _language_server_id: &LanguageServerId,
        completion: Completion,
    ) -> Option<CodeLabel> {
        completion_label(completion)
    }
}

fn settings(id: &LanguageServerId, worktree: &Worktree) -> Option<LspSettings> {
    LspSettings::for_worktree(id.as_ref(), worktree).ok()
}

/// The newest released toolchain, downloaded unless an earlier start already did.
/// Without a network, whatever was downloaded before will do.
fn downloaded(id: &LanguageServerId) -> Result<String> {
    let status = |status| zed::set_language_server_installation_status(id, &status);

    status(LanguageServerInstallationStatus::CheckingForUpdate);
    let command = newest(|| status(LanguageServerInstallationStatus::Downloading))
        .or_else(|error| earlier_download().ok_or(error));
    status(match &command {
        Ok(_) => LanguageServerInstallationStatus::None,
        Err(error) => LanguageServerInstallationStatus::Failed(error.clone()),
    });
    command
}

fn newest(downloading: impl FnOnce()) -> Result<String> {
    let (os, architecture) = zed::current_platform();
    let wanted = asset(os, architecture)?;
    let release = zed::latest_github_release(
        REPOSITORY,
        GithubReleaseOptions {
            require_assets: true,
            pre_release: false,
        },
    )?;
    let directory = format!("{DOWNLOAD}{}", release.version);
    let command = format!("{directory}/{TOOLCHAIN}");

    if !Path::new(&command).is_file() {
        let asset = release
            .assets
            .iter()
            .find(|asset| asset.name == wanted)
            .ok_or_else(|| format!("release {} has no {wanted}", release.version))?;

        downloading();
        zed::download_file(&asset.download_url, &directory, DownloadedFileType::GzipTar)?;
        zed::make_file_executable(&command)?;

        for old in downloads().filter(|name| *name != directory) {
            // One that is still running, or otherwise stays, does no harm.
            let _ = fs::remove_dir_all(old);
        }
    }

    Ok(command)
}

fn earlier_download() -> Option<String> {
    downloads()
        .map(|directory| format!("{directory}/{TOOLCHAIN}"))
        .find(|command| Path::new(command).is_file())
}

fn downloads() -> impl Iterator<Item = String> {
    fs::read_dir(".")
        .into_iter()
        .flatten()
        .filter_map(|entry| entry.ok()?.file_name().into_string().ok())
        .filter(|name| name.starts_with(DOWNLOAD))
}

/// What `.github/workflows/release.yml` calls the toolchain for a platform.
fn asset(os: Os, architecture: Architecture) -> Result<String> {
    let system = match os {
        Os::Mac => Ok("apple-darwin"),
        Os::Linux => Ok("unknown-linux-gnu"),
        Os::Windows => Err("there is no Marmelade toolchain for Windows yet"),
    }?;
    let processor = match architecture {
        Architecture::Aarch64 => Ok("aarch64"),
        Architecture::X8664 => Ok("x86_64"),
        Architecture::X86 => Err("there is no Marmelade toolchain for 32-bit x86"),
    }?;
    Ok(format!("lady-{processor}-{system}.tar.gz"))
}

/// Present completions like Zed's Rust support: the name and its type form one
/// syntax-highlighted row, while filtering still considers only the name.
fn completion_label(completion: Completion) -> Option<CodeLabel> {
    let Completion {
        label,
        label_details,
        kind,
        detail,
        ..
    } = completion;
    let detail = label_details
        .as_ref()
        .and_then(|details| details.description.as_deref())
        .or(detail.as_deref())
        .map(str::trim)
        .filter(|detail| !detail.is_empty())
        .map(|detail| detail.replace('\n', " "));

    match (kind, detail) {
        (Some(CompletionKind::Field | CompletionKind::Property), Some(detail)) => {
            // A declaration inside braces is a record field to the Marmelade
            // grammar, so the name receives the property colour and the rest is
            // highlighted as a type annotation.
            typed_code_label(&label, &detail, "{ ", " }")
        }
        (Some(CompletionKind::Function | CompletionKind::Method), Some(detail)) => {
            typed_code_label(&label, &detail, "", " := ???")
        }
        (
            Some(CompletionKind::Variable | CompletionKind::Constant | CompletionKind::Value),
            Some(detail),
        ) => Some(variable_code_label(&label, &detail, kind?)),
        (kind, _) => {
            let highlight = match kind? {
                CompletionKind::Class | CompletionKind::Interface => "type",
                CompletionKind::Constructor => "type",
                CompletionKind::Field | CompletionKind::Property => "property",
                CompletionKind::Function | CompletionKind::Method => "function",
                CompletionKind::Variable => "variable",
                CompletionKind::Constant | CompletionKind::Value => "constant",
                CompletionKind::Keyword => "keyword",
                _ => return None,
            };
            let length = label.len();
            Some(CodeLabel {
                code: String::new(),
                spans: vec![CodeLabelSpan::literal(label, Some(highlight.to_owned()))],
                filter_range: (0..length).into(),
            })
        }
    }
}

/// Put `name :: type` inside enough source for Tree-sitter to identify every
/// token, but display only the declaration head.
fn typed_code_label(name: &str, detail: &str, prefix: &str, suffix: &str) -> Option<CodeLabel> {
    let shown = format!("{name} :: {detail}");
    let start = prefix.len();
    let end = start + shown.len();
    Some(CodeLabel {
        code: format!("{prefix}{shown}{suffix}"),
        spans: vec![CodeLabelSpan::code_range(start..end)],
        filter_range: (0..name.len()).into(),
    })
}

/// Local values need an explicit name span: a declaration at the top level would
/// otherwise colour their name as a function. Its type still comes from parsed
/// Marmelade source.
fn variable_code_label(name: &str, detail: &str, kind: CompletionKind) -> CodeLabel {
    let type_prefix = "value :: ";
    let code = format!("{type_prefix}{detail} := ???");
    let type_start = type_prefix.len();
    let type_end = type_start + detail.len();
    let highlight = match kind {
        CompletionKind::Constant | CompletionKind::Value => "constant",
        _ => "variable",
    };

    CodeLabel {
        code,
        spans: vec![
            CodeLabelSpan::literal(name, Some(highlight.to_owned())),
            CodeLabelSpan::literal(" :: ", None),
            CodeLabelSpan::code_range(type_start..type_end),
        ],
        filter_range: (0..name.len()).into(),
    }
}

zed::register_extension!(Marmelade);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_download_is_one_the_release_makes() {
        let workflow = include_str!("../../../.github/workflows/release.yml");
        for os in [Os::Mac, Os::Linux] {
            for architecture in [Architecture::Aarch64, Architecture::X8664] {
                let asset = asset(os, architecture).expect("a supported platform");
                let target = asset
                    .trim_start_matches("lady-")
                    .trim_end_matches(".tar.gz");
                assert!(workflow.contains(&format!("target: {target},")), "{target}");
            }
        }
    }
}
