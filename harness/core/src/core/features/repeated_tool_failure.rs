//! Stops a turn whose model keeps repeating a tool call that fails the same way.
//!
//! A model that reads the same failure for the same call can issue that call again and again
//! until the context or the session runs out. When the host sets
//! `settings.turn.max_identical_tool_failures`, Core completes the turn once that many tool calls
//! in a row failed the same call, with the same arguments and the same result.
//!
//! Each failed call counts, including identical parallel calls in one reply, so a model cannot
//! run more identical failures than the limit by sending them in fewer replies. Core checks the
//! count when a reply's tool batch finishes: every call of that reply has run, and the turn stops
//! before the model is asked again.
//!
//! A `run_typescript` call counts as the calls its program made, which never match a direct call.
//! A program stops before a call that would pass the limit, and its batch then ends the turn.
//! A failed `run_typescript` call still counts as itself too, so identical failing programs stop
//! even when their own calls succeeded first.
//!
//! The count comes from the model context and the active turn's program calls, so a checkpoint
//! restore keeps it. The turn keeps only the program calls the newest count read.
//!
//! Apart from that stop, `settings.turn.note_repeated_tool_failures` adds a note to a result when
//! the call before it failed the same call the same way. The note blocks nothing, and also reads
//! a `bash` command that exited non-zero as failed, which the stop counts as a success. It skips
//! what a model can expect to repeat: a silent `bash` exit 1 (`grep`, `test`, `pgrep`), a command
//! that sleeps before it looks again, and a transient network error.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::core::features::large_output::same_for_the_model;
use crate::core::model_context::ModelContext;
use crate::core::wire::content::ContentBlock;
use crate::core::wire::message::{
    AssistantPart, AssistantSemanticPart, Message, ToolArguments, ToolOutcome,
};

/// The Turn's output when Core stops it.
pub(crate) const STOP_MESSAGE: &str = "Stopped this turn because the same tool call failed repeatedly. Send a new message to try a different approach.";

pub(crate) const PROGRAM_STOPPED: &str = "RepeatedToolFailure";

/// Added to a repeated failure's result for the model to read.
pub(crate) const REPEATED_NOTE: &str = "[Note: this same call, with the same arguments, has now failed at least twice in a row with the same result. Check the actual state before you run it again, or change your approach.]";

/// Lowercase fragments of a failure that the same call can get past on its own.
const TRANSIENT_ERRORS: &[&str] = &[
    "could not resolve host",
    "temporary failure in name resolution",
    "network is unreachable",
    "connection refused",
    "connection reset",
    "connection timed out",
    "too many requests",
    "bad gateway",
    "service unavailable",
    "gateway timeout",
    "mcp_timeout",
    "mcp_transport_disconnected",
];

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(crate) struct ProgramFailure {
    pub(crate) tool: String,
    pub(crate) arguments: Value,
    pub(crate) error: Value,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) content: Vec<ContentBlock>,
}

pub(crate) enum ProgramCall {
    Succeeded,
    Failed(ProgramFailure),
}

/// The newest failing calls of one `run_typescript` program.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(crate) struct ProgramCalls {
    pub(crate) call_id: String,
    pub(crate) failing: FailingCalls,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(crate) stopped: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(crate) struct FailingCalls {
    pub(crate) failure: ProgramFailure,
    pub(crate) count: u32,
    pub(crate) every_call: bool,
}

impl ProgramCalls {
    /// `None` unless the newest call failed; the `run_typescript` call then counts as itself.
    pub(crate) fn new(call_id: &str, calls: impl IntoIterator<Item = ProgramCall>) -> Option<Self> {
        let mut made_calls = false;
        let mut failing: Option<FailingCalls> = None;
        for call in calls {
            failing = match (call, failing) {
                (ProgramCall::Succeeded, _) => None,
                (ProgramCall::Failed(failure), Some(mut run)) if run.failure == failure => {
                    run.count = run.count.saturating_add(1);
                    Some(run)
                }
                (ProgramCall::Failed(failure), _) => Some(FailingCalls {
                    failure,
                    count: 1,
                    every_call: !made_calls,
                }),
            };
            made_calls = true;
        }
        failing.map(|failing| Self {
            call_id: call_id.to_string(),
            failing,
            stopped: false,
        })
    }
}

enum Failure<'a> {
    Direct {
        tool_name: &'a str,
        arguments: Arguments<'a>,
        content: &'a [ContentBlock],
    },
    Program(&'a ProgramFailure),
}

impl Failure<'_> {
    /// The same call, with the same arguments, read back the same way.
    fn same_as(&self, other: &Self) -> bool {
        match (self, other) {
            (
                Self::Direct {
                    tool_name,
                    arguments,
                    content,
                },
                Self::Direct {
                    tool_name: other_tool_name,
                    arguments: other_arguments,
                    content: other_content,
                },
            ) => {
                tool_name == other_tool_name
                    && arguments == other_arguments
                    && without_note(content).len() == without_note(other_content).len()
                    && without_note(content)
                        .iter()
                        .zip(without_note(other_content))
                        .all(|(a, b)| same_for_the_model(a, b))
            }
            (Self::Program(a), Self::Program(b)) => a == b,
            _ => false,
        }
    }
}

/// The result as the tool returned it, so a noted failure still matches the next one.
fn without_note(content: &[ContentBlock]) -> &[ContentBlock] {
    match content.split_last() {
        Some((ContentBlock::Text(text), result)) if text.text == REPEATED_NOTE => result,
        _ => content,
    }
}

/// The JSON a `bash` result holds, when its command exited non-zero.
fn exited_non_zero(tool_name: &str, content: &[ContentBlock]) -> Option<Value> {
    if tool_name != "bash" {
        return None;
    }
    let [ContentBlock::Text(text)] = without_note(content) else {
        return None;
    };
    let output: Value = serde_json::from_str(&text.text).ok()?;
    let code = output.get("returncode")?.as_i64()?;
    (code != 0).then_some(output)
}

/// Whether a failed call is one a model can expect to make again.
fn expected_to_repeat(
    tool_name: &str,
    arguments: &Arguments<'_>,
    content: &[ContentBlock],
) -> bool {
    if tool_name == "bash"
        && let Arguments::Json(arguments) = arguments
        && arguments
            .get("command")
            .and_then(Value::as_str)
            .is_some_and(|command| command.split_whitespace().any(|word| word == "sleep"))
    {
        return true;
    }
    if let Some(output) = exited_non_zero(tool_name, content)
        && output["returncode"] == 1
        && ["stdout", "stderr"]
            .iter()
            .all(|stream| output[stream].as_str().is_none_or(str::is_empty))
    {
        return true;
    }
    content.iter().any(|block| {
        let ContentBlock::Text(text) = block else {
            return false;
        };
        let text = text.text.to_lowercase();
        TRANSIENT_ERRORS.iter().any(|error| text.contains(error))
    })
}

/// Adds [`REPEATED_NOTE`] to the newest result when the two newest tool calls of the turn failed
/// the same call the same way. Call it once a reply's results are in the context.
pub(crate) fn note_repeat(context: &mut ModelContext) {
    let run = newest_run(context, &[], 2, false, true);
    let Some(Failure::Direct {
        tool_name,
        arguments,
        content,
    }) = &run.newest
    else {
        return;
    };
    if run.count < 2 || expected_to_repeat(tool_name, arguments, content) {
        return;
    }
    context.append_to_newest_tool_result(ContentBlock::text(REPEATED_NOTE));
}

/// Parsed arguments compare by value, so key order and spacing do not matter.
#[derive(PartialEq)]
enum Arguments<'a> {
    Json(&'a Value),
    InvalidJson(&'a str),
}

struct Run<'a> {
    newest: Option<Failure<'a>>,
    count: u32,
    programs_read: Vec<&'a str>,
}

impl<'a> Run<'a> {
    fn extend(&mut self, failure: Failure<'a>, count: u32) -> bool {
        match &self.newest {
            Some(newest) if !newest.same_as(&failure) => return false,
            Some(_) => {}
            None => self.newest = Some(failure),
        }
        self.count = self.count.saturating_add(count);
        true
    }
}

/// Whether the newest `limit` tool calls each failed the same call the same way, or a program of
/// the turn stopped at the limit.
///
/// Reads newest first, one call at a time, across replies. A success, a different failure, or
/// any message that is not a reply or a tool result, such as the turn's user message, steering, a
/// notification or a compaction summary, ends the run. A `run_typescript` call is read both as
/// the calls of its program and as itself.
pub(crate) fn limit_reached(context: &ModelContext, programs: &[ProgramCalls], limit: u32) -> bool {
    programs.iter().any(|calls| calls.stopped)
        || newest_run(context, &[], limit, false, false).count >= limit
        || newest_run(context, programs, limit, false, false).count >= limit
}

/// Keeps the program calls the newest count read; a later count stops before older ones.
pub(crate) fn retain_counted(context: &ModelContext, programs: &mut Vec<ProgramCalls>, limit: u32) {
    let read = newest_run(context, programs, limit, false, false)
        .programs_read
        .into_iter()
        .map(str::to_string)
        .collect::<Vec<_>>();
    programs.retain(|calls| read.contains(&calls.call_id));
    for calls in programs.iter_mut() {
        calls.stopped = false;
    }
}

/// Counts a running program's failures, before its reply's results are in the model context.
#[derive(Clone, Copy)]
pub(crate) struct ProgramLimit<'a> {
    context: &'a ModelContext,
    programs: &'a [ProgramCalls],
    limit: u32,
}

impl<'a> ProgramLimit<'a> {
    pub(crate) fn new(context: &'a ModelContext, programs: &'a [ProgramCalls], limit: u32) -> Self {
        Self {
            context,
            programs,
            limit,
        }
    }

    /// `earlier_siblings`: the reply's earlier calls in call order, `None` where one ends the run.
    pub(crate) fn reached(
        self,
        calls: Option<&ProgramCalls>,
        earlier_siblings: &[Option<ProgramCalls>],
    ) -> bool {
        let Some(failing) = calls.map(|calls| &calls.failing) else {
            return false;
        };
        let mut count = failing.count;
        let mut every_call = failing.every_call;
        for sibling in earlier_siblings.iter().rev() {
            if count >= self.limit || !every_call {
                return count >= self.limit;
            }
            match sibling {
                Some(sibling) if sibling.failing.failure == failing.failure => {
                    count = count.saturating_add(sibling.failing.count);
                    every_call = sibling.failing.every_call;
                }
                _ => return false,
            }
        }
        if count >= self.limit || !every_call {
            return count >= self.limit;
        }
        let earlier = newest_run(self.context, self.programs, self.limit, true, false);
        let same = earlier
            .newest
            .is_some_and(|newest| newest.same_as(&Failure::Program(&failing.failure)));
        same && count.saturating_add(earlier.count) >= self.limit
    }

    pub(crate) fn stored(self, call_id: &str) -> Option<&'a ProgramCalls> {
        stored_calls(self.programs, call_id)
    }
}

fn stored_calls<'a>(programs: &'a [ProgramCalls], call_id: &str) -> Option<&'a ProgramCalls> {
    programs.iter().rev().find(|calls| calls.call_id == call_id)
}

fn newest_run<'a>(
    context: &'a ModelContext,
    programs: &'a [ProgramCalls],
    limit: u32,
    skip_open_reply: bool,
    exit_codes_fail: bool,
) -> Run<'a> {
    let mut run = Run {
        newest: None,
        count: 0,
        programs_read: Vec::new(),
    };
    let mut results = Vec::new();
    let mut messages = context.messages().iter().rev().peekable();
    if skip_open_reply
        && messages
            .peek()
            .is_some_and(|stored| matches!(stored.message, Message::Assistant { .. }))
    {
        messages.next();
    }
    for stored in messages {
        match &stored.message {
            Message::Tool {
                tool_call_id,
                name,
                outcome,
                content,
                ..
            } => results.push((
                tool_call_id.as_str(),
                name.as_str(),
                *outcome,
                content.as_slice(),
            )),
            Message::Assistant { content } if !results.is_empty() => {
                // The results of this reply's calls, newest first.
                for (call_id, tool_name, outcome, result) in results.drain(..) {
                    if let Some(program) = stored_calls(programs, call_id) {
                        run.programs_read.push(program.call_id.as_str());
                        let failing = &program.failing;
                        if !run.extend(Failure::Program(&failing.failure), failing.count)
                            || run.count >= limit
                            || !failing.every_call
                        {
                            return run;
                        }
                        continue;
                    }
                    if outcome == ToolOutcome::Success
                        && !(exit_codes_fail && exited_non_zero(tool_name, result).is_some())
                    {
                        return run;
                    }
                    let Some(arguments) = call_arguments(content, call_id) else {
                        return run;
                    };
                    let failure = Failure::Direct {
                        tool_name,
                        arguments,
                        content: result,
                    };
                    if !run.extend(failure, 1) || run.count >= limit {
                        return run;
                    }
                }
            }
            _ => return run,
        }
    }
    run
}

fn call_arguments<'a>(content: &'a [AssistantPart], call_id: &str) -> Option<Arguments<'a>> {
    content.iter().find_map(|part| match part {
        AssistantPart::Semantic(AssistantSemanticPart::ToolCall { id, arguments, .. })
            if id == call_id =>
        {
            Some(match arguments {
                ToolArguments::Json { value, .. } => Arguments::Json(value),
                ToolArguments::InvalidJson { raw, .. } => Arguments::InvalidJson(raw),
            })
        }
        _ => None,
    })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::core::features::large_output::{Policy, ResultDisposition, evaluate_result};
    use crate::core::wire::message::StoredMessage;
    use crate::core::wire::tool::{ProtocolError, ToolResult};

    const LIMIT: u32 = 3;

    /// What the model reads when `bash` fails with `output`, which Core saves as a large output
    /// to `saved_to`, or fails to save when `saved_to` is `None`. The excerpt keeps enough of the
    /// output to tell two outputs apart.
    fn large_failure(call_id: &str, output: &str, saved_to: Option<&str>) -> Vec<ContentBlock> {
        let policy = Policy::Filesystem {
            max_output_tokens: 100,
            model_visible_output_tokens: 100,
        };
        let failure: ToolResult = serde_json::from_value(json!({
            "type": "failure",
            "content": [{"type": "text", "text": output}],
            "error": {"code": "command_failed", "message": "Command failed. Return code: 1", "retryable": false, "details": null},
        }))
        .unwrap();
        let Some(ResultDisposition::Write(pending)) =
            evaluate_result(&policy, "bash", call_id, failure)
                .unwrap()
                .map(|evaluated| evaluated.disposition)
        else {
            panic!("the output is large enough to save");
        };
        let received = match saved_to {
            Some(path) => pending.complete(path),
            None => pending.fail(&ProtocolError {
                code: "filesystem_write_failed".to_string(),
                message: "disk full".to_string(),
                retryable: false,
                details: Value::Null,
            }),
        };
        received.content().to_vec()
    }

    /// A turn in which the model ran `pytest` once per output, oldest first, and each run failed
    /// with that output, which Core saved to a file named after the call, or failed to save.
    fn turn_with_failures(outputs: &[&str], saved: bool) -> ModelContext {
        let mut messages = vec![Message::user_text("run the tests")];
        for (attempt, output) in outputs.iter().enumerate() {
            let call_id = format!("call-{attempt}");
            let path = format!("/home/user/tool-results/bash-{call_id}.json");
            let content = large_failure(&call_id, output, saved.then_some(path.as_str()));
            messages.push(Message::assistant(vec![AssistantPart::Semantic(
                AssistantSemanticPart::ToolCall {
                    id: call_id.clone(),
                    name: "bash".to_string(),
                    arguments: ToolArguments::Json {
                        raw: r#"{"command":"pytest"}"#.to_string(),
                        value: json!({"command": "pytest"}),
                    },
                    meta: None,
                },
            )]));
            messages.push(Message::tool_failure(call_id, "bash".to_string(), content));
        }
        ModelContext::new(messages.into_iter().map(StoredMessage::visible).collect())
    }

    /// One reply that calls `tool` with `arguments`, and the result it reads.
    fn call(
        call_id: &str,
        tool: &str,
        arguments: &Value,
        failed: bool,
        output: &str,
    ) -> [Message; 2] {
        let reply = Message::assistant(vec![AssistantPart::Semantic(
            AssistantSemanticPart::ToolCall {
                id: call_id.to_string(),
                name: tool.to_string(),
                arguments: ToolArguments::Json {
                    raw: arguments.to_string(),
                    value: arguments.clone(),
                },
                meta: None,
            },
        )]);
        let content = vec![ContentBlock::text(output)];
        let result = if failed {
            Message::tool_failure(call_id.to_string(), tool.to_string(), content)
        } else {
            Message::tool_success_text(call_id.to_string(), tool.to_string(), output)
        };
        [reply, result]
    }

    /// Runs `note_repeat` after each call, as Core does after each reply, and returns which
    /// results got the note.
    fn noted(calls: &[(&str, Value, bool, String)]) -> Vec<bool> {
        let mut context = ModelContext::new(vec![StoredMessage::visible(Message::user_text("go"))]);
        calls
            .iter()
            .enumerate()
            .map(|(index, (tool, arguments, failed, output))| {
                let messages = call(&format!("call-{index}"), tool, arguments, *failed, output);
                context.extend(messages.into_iter().map(StoredMessage::visible));
                note_repeat(&mut context);
                let Some(Message::Tool { content, .. }) =
                    context.messages().last().map(|stored| &stored.message)
                else {
                    panic!("the context ends with a tool result");
                };
                without_note(content).len() != content.len()
            })
            .collect()
    }

    fn shell(command: &str, returncode: i64, stdout: &str) -> (&'static str, Value, bool, String) {
        let output = json!({
            "command": command,
            "stdout": stdout,
            "stderr": "",
            "returncode": returncode,
            "was_truncated": false,
        });
        (
            "bash",
            json!({"command": command}),
            false,
            output.to_string(),
        )
    }

    fn failed_read(path: &str, error: &str) -> (&'static str, Value, bool, String) {
        ("read_file", json!({"path": path}), true, error.to_string())
    }

    ///
    /// *Prepare*: The same call fails the same way again and again: a tool failure, and a `bash`
    /// command that exits non-zero with output.
    /// *Do*: Look for a repeat after each call.
    /// *Assert*: Every result from the second one on gets the note, so a noted result still
    /// matches the next one.
    ///
    #[test]
    fn a_repeated_failure_is_noted_from_the_second_one_on() {
        for (case, failure) in [
            ("tool failure", failed_read("a.txt", "no such file")),
            ("bash exit code", shell("pytest", 1, "1 failed")),
            ("silent exit code 2", shell("grep x missing", 2, "")),
        ] {
            assert_eq!(
                noted(&[failure.clone(), failure.clone(), failure]),
                [false, true, true],
                "{case}"
            );
        }
    }

    ///
    /// *Prepare*: Pairs and runs of calls that a model can expect to repeat, or that differ.
    /// *Do*: Look for a repeat after each call.
    /// *Assert*: No result gets the note.
    ///
    #[test]
    fn expected_or_different_calls_are_not_noted() {
        let read = failed_read("a.txt", "no such file");
        let edit = (
            "write_file",
            json!({"path": "a.txt"}),
            false,
            "written".to_string(),
        );
        let poll = (
            "process_output",
            json!({"process_id": "p1"}),
            false,
            "running".to_string(),
        );
        for (case, calls) in [
            (
                "a file change in between",
                vec![read.clone(), edit, read.clone()],
            ),
            (
                "other arguments",
                vec![read.clone(), failed_read("b.txt", "no such file")],
            ),
            (
                "other result",
                vec![read, failed_read("a.txt", "permission denied")],
            ),
            ("successful polls", vec![poll.clone(), poll]),
            ("successful command", vec![shell("ls", 0, "a.txt"); 2]),
            ("silent exit code 1", vec![shell("pgrep server", 1, ""); 2]),
            (
                "a command that waits",
                vec![shell("sleep 5 && ./ready.sh", 1, "not ready"); 2],
            ),
            (
                "a transient network error",
                vec![shell("curl localhost", 7, "Connection refused"); 2],
            ),
            (
                "output of another tool that reads like a command's",
                vec![
                    (
                        "read_file",
                        json!({}),
                        false,
                        r#"{"returncode":2}"#.to_string()
                    );
                    2
                ],
            ),
        ] {
            assert!(!noted(&calls).contains(&true), "{case}");
        }
    }

    ///
    /// *Prepare*: The same call failed before and after a new user message.
    /// *Do*: Look for a repeat.
    /// *Assert*: The message restarts the count, so the result gets no note.
    ///
    #[test]
    fn a_user_message_restarts_the_note_count() {
        let (tool, arguments, failed, output) = failed_read("a.txt", "no such file");
        let mut messages = vec![Message::user_text("go")];
        messages.extend(call("call-1", tool, &arguments, failed, &output));
        messages.push(Message::user_text("try again"));
        messages.extend(call("call-2", tool, &arguments, failed, &output));
        let mut context =
            ModelContext::new(messages.into_iter().map(StoredMessage::visible).collect());
        let before = context.messages().to_vec();

        note_repeat(&mut context);

        assert_eq!(context.messages(), before);
    }

    ///
    /// *Prepare*: `pytest` failed three times with a large output, which Core saved, or failed to
    /// save, to a file named after each call.
    /// *Do*: Check the limit of three.
    /// *Assert*: Receipts that differ only by their file count as the same failure. A receipt
    /// whose output differs does not, even when it is the oldest one.
    ///
    #[test]
    fn large_failures_compare_without_the_file_of_their_call() {
        let same = "x".repeat(400);
        let different = "y".repeat(400);
        let unsaved = "x".repeat(100_001);
        for (case, outputs, saved, expected) in [
            ("saved, same output", [&same, &same, &same], true, true),
            (
                "save failed, same output",
                [&unsaved, &unsaved, &unsaved],
                false,
                true,
            ),
            (
                "saved, oldest output differs",
                [&different, &same, &same],
                true,
                false,
            ),
        ] {
            // Prepare
            let context = turn_with_failures(&outputs.map(String::as_str), saved);

            // Do
            let reached = limit_reached(&context, &[], LIMIT);

            // Assert
            assert_eq!(reached, expected, "{case}");
        }
    }
}
