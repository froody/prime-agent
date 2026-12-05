//! The yes/no confirm selector: the shared menu grammar over the title,
//! the message as its description lines, and a small option list that
//! answers the pending question.

use crate::keybindings::KeybindingsManager;
use crate::menu_panel::{hint_row, key_hint, menu_row};
use crate::theme::{Theme, ThemeColor};
use crate::width::truncate_line;
use crate::Line;

/// One answer to the pending question.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfirmAction {
    /// Enter on an option: its label.
    Select(String),
    /// Escape or ctrl+c: the question was declined.
    Cancel,
    /// Navigation only.
    None,
}

/// One selectable option in a [`ConfirmPanel`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfirmOption {
    /// Machine-readable value returned by [`ConfirmAction::Select`].
    pub value: String,
    /// Human-readable label rendered in the option row.
    pub label: String,
}

impl ConfirmOption {
    /// Build an option carrying a separate selection value and display label.
    #[must_use]
    pub fn new(value: impl Into<String>, label: impl Into<String>) -> Self {
        Self {
            value: value.into(),
            label: label.into(),
        }
    }
}

/// A pending confirm. Owns the editor dock while open.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfirmPanel {
    title: String,
    message: Vec<String>,
    options: Vec<ConfirmOption>,
    selected: usize,
}

impl ConfirmPanel {
    /// The Yes/No confirm of a pending question (`title`, `message`).
    #[must_use]
    pub fn yes_no(title: &str, message: &str) -> Self {
        Self::with_options(
            title,
            message,
            vec![
                ConfirmOption::new("Yes", "Yes"),
                ConfirmOption::new("No", "No"),
            ],
        )
    }

    /// A multi-option confirm panel (`title`, `body`, `options`).
    #[must_use]
    pub fn with_options(title: &str, body: &str, options: Vec<ConfirmOption>) -> Self {
        ConfirmPanel {
            title: title.to_string(),
            message: body
                .lines()
                .map(str::trim)
                .filter(|line| !line.is_empty())
                .map(str::to_string)
                .collect(),
            options,
            selected: 0,
        }
    }

    /// One key id: up/down move, confirm selects, escape and ctrl+c
    /// cancel.
    pub fn handle_key(&mut self, kb: &KeybindingsManager, id: &str) -> ConfirmAction {
        if id == "ctrl+c" {
            return ConfirmAction::Cancel;
        }
        if kb.matches(id, "tui.select.cancel") {
            return ConfirmAction::Cancel;
        }
        if kb.matches(id, "tui.select.up") {
            self.selected = self.selected.saturating_sub(1);
            return ConfirmAction::None;
        }
        if kb.matches(id, "tui.select.down") {
            self.selected = (self.selected + 1).min(self.options.len().saturating_sub(1));
            return ConfirmAction::None;
        }
        if kb.matches(id, "tui.select.confirm") {
            return ConfirmAction::Select(
                self.options
                    .get(self.selected)
                    .map(|option| option.value.clone())
                    .unwrap_or_default(),
            );
        }
        ConfirmAction::None
    }

    /// The pane's rendered rows.
    #[must_use]
    pub fn render(&self, theme: &Theme, width: usize, kb: &KeybindingsManager) -> Vec<Line> {
        let mut lines: Vec<Line> = Vec::new();
        lines.push(Vec::new());
        lines.push(vec![crate::Span::raw(format!("  {}", self.title))]);
        for line in &self.message {
            lines.push(truncate_line(
                &vec![theme.fg_span(ThemeColor::Muted, format!("  {line}"))],
                width,
                "",
            ));
        }
        lines.push(Vec::new());
        for (index, option) in self.options.iter().enumerate() {
            lines.push(menu_row(
                theme,
                width,
                vec![crate::Span::raw(option.label.clone())],
                &[],
                index == self.selected,
            ));
        }
        lines.push(Vec::new());
        lines.push(hint_row(theme, width, &hint(kb)));
        lines
    }
}

/// The pane's key hint: the shared hint-row grammar (an unbound action is
/// omitted, never advertised with a default key).
fn hint(kb: &KeybindingsManager) -> String {
    [
        key_hint(kb, &["tui.select.up", "tui.select.down"], "navigate"),
        key_hint(kb, &["tui.select.confirm"], "select"),
        key_hint(kb, &["tui.select.cancel"], "close"),
    ]
    .into_iter()
    .flatten()
    .collect::<Vec<String>>()
    .join(" · ")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kb() -> KeybindingsManager {
        KeybindingsManager::new()
    }

    #[test]
    fn yes_no_moves_and_selects() {
        let mut panel = ConfirmPanel::yes_no("Import session", "Replace current session?");
        assert_eq!(panel.handle_key(&kb(), "down"), ConfirmAction::None);
        assert_eq!(
            panel.handle_key(&kb(), "enter"),
            ConfirmAction::Select("No".to_string())
        );
        assert_eq!(panel.handle_key(&kb(), "up"), ConfirmAction::None);
        assert_eq!(
            panel.handle_key(&kb(), "enter"),
            ConfirmAction::Select("Yes".to_string())
        );
    }

    #[test]
    fn escape_and_ctrl_c_cancel() {
        let mut panel = ConfirmPanel::yes_no("t", "m");
        assert_eq!(panel.handle_key(&kb(), "escape"), ConfirmAction::Cancel);
        assert_eq!(panel.handle_key(&kb(), "ctrl+c"), ConfirmAction::Cancel);
    }

    #[test]
    fn the_message_lines_render() {
        let theme = crate::theme::Theme::builtin("prime", crate::theme::ColorMode::TrueColor);
        let panel = ConfirmPanel::yes_no(
            "Session cwd not found",
            "cwd from session file does not exist\n/old/path\n\ncontinue in current cwd\n/new/path",
        );
        let rows = panel.render(&theme, 80, &kb());
        let text = rows
            .iter()
            .map(|line| {
                line.iter()
                    .map(|span| span.content.clone())
                    .collect::<String>()
            })
            .collect::<Vec<_>>();
        assert!(text.iter().any(|row| row.contains("Session cwd not found")));
        assert!(text
            .iter()
            .any(|row| row.contains("continue in current cwd")));
        assert!(text.iter().any(|row| row.contains("› Yes")));
        assert!(text.iter().any(|row| row.contains("  No")));
        assert!(text
            .iter()
            .any(|row| row.contains("↑/↓ navigate · Enter select · Esc close")));
    }

    #[test]
    fn with_options_navigates_three_choices_and_returns_machine_values() {
        let mut panel = ConfirmPanel::with_options(
            "Confirm tool: bash",
            "rm -rf /tmp/demo
Risk: destructive command",
            vec![
                ConfirmOption::new("approve_once", "Approve once"),
                ConfirmOption::new("approve_session", "Approve for session"),
                ConfirmOption::new("deny", "Deny"),
            ],
        );
        assert_eq!(
            panel.handle_key(&kb(), "enter"),
            ConfirmAction::Select("approve_once".to_string())
        );
        assert_eq!(panel.handle_key(&kb(), "down"), ConfirmAction::None);
        assert_eq!(
            panel.handle_key(&kb(), "enter"),
            ConfirmAction::Select("approve_session".to_string())
        );
        assert_eq!(panel.handle_key(&kb(), "down"), ConfirmAction::None);
        assert_eq!(
            panel.handle_key(&kb(), "enter"),
            ConfirmAction::Select("deny".to_string())
        );
        let theme = crate::theme::Theme::builtin("prime", crate::theme::ColorMode::TrueColor);
        let rendered: Vec<String> = panel
            .render(&theme, 80, &kb())
            .into_iter()
            .map(|line| line.into_iter().map(|span| span.content).collect())
            .collect();
        assert!(rendered.iter().any(|row| row.contains("Approve once")));
        assert!(rendered
            .iter()
            .any(|row| row.contains("Approve for session")));
        assert!(rendered.iter().any(|row| row.contains("› Deny")));
    }
}
