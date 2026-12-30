//! `read_file` on an image file: the Core-owned output schema accepts the
//! image metadata next to the text output, the model receives the image block,
//! and each exposure describes what an image read returns.

use super::turn_lifecycle::{
    completion_failed, failed_candidate, rejected_input_note, turn_failed,
};
use super::*;
use crate::core::testing::{AssistantPart, ContentBlock, Message};

const READ_FILE_TEXT_DESCRIPTION: &str = "Read a text file with optional zero-indexed line offset and limit. When `was_truncated` is true, read on from `next_offset`. An offset past the end of the file is an error. A directory reads as a listing of its entries, one per line with `/` after each subdirectory, at most 500 at a time.";
const READ_FILE_DOCUMENTS: &str =
    "PDF, Word, PowerPoint, and email files return their extracted text.";
/// The note Core keeps in place of an image the provider rejected.
pub(super) const REJECTED_IMAGE_NOTE: &str =
    "[Image omitted: the model provider rejected the request that held it.]";
/// A 1x1 PNG: Core omits an image whose header does not parse.
pub(super) const PNG_BASE64: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==";

fn with_read_file(read_file: Value) -> HarnessConfig {
    let mut value = serde_json::to_value(config()).unwrap();
    value["settings"]["tools"]["file_system"] = json!({"mode": "enabled", "read_file": read_file});
    serde_json::from_value(value).expect("read_file support deserializes")
}

fn image_output(path: &str) -> Value {
    json!({"path": path, "mime_type": "image/png", "file_size_bytes": 11})
}

/// The content a Runtime returns for an image read: its metadata as JSON text, then the image.
fn image_content(path: &str) -> Value {
    json!([
        {"type": "text", "text": image_output(path).to_string()},
        {"type": "image", "data": PNG_BASE64, "mimeType": "image/png"},
    ])
}

/// The result Core commits for one direct `read_file` call that returns `result`.
fn committed_read_file_result(result: Value) -> Value {
    let mut session = HarnessSession::create(config()).expect("session creates");
    let started = accepted_value(session.apply(input(
        1,
        user_message("turn-read-file-schema", "read the file", "queue"),
    )));
    let completion_action_id = dispatched_action_id(&started).to_string();
    let pending = accepted_value(session.apply(input(
        2,
        tool_call_completion(
            &completion_action_id,
            vec![tool_call(
                "call-read-file-schema",
                "read_file",
                json!({"path": "picture.png"}),
            )],
        ),
    )));
    let action = &pending["transition"]["next"]["directives"][0]["action"];
    let resumed = accepted_value(session.apply(input(
        3,
        json!({
            "type": "tool_succeeded",
            "action_id": action["action_id"],
            "call_id": action["call_id"],
            "result": result,
        }),
    )));
    let committed = &resumed["transition"]["observations"][0];
    assert_eq!(committed["type"], "tool_result_committed");
    committed["result"].clone()
}

/// AC6.
/// *Prepare*: A Session declares native `read_file` images, and its model reads images.
/// *Do*: The model calls `read_file` on a PNG file, and the Runtime returns the image
/// metadata as `structured_content` with the metadata text and the image as `content`.
/// *Assert*: Core commits the result unchanged, and the next model input holds the tool
/// message with the metadata text and the image block.
#[test]
fn ac6_direct_read_file_image_reaches_the_model_as_an_image_block() {
    let turn_id = "turn-read-file-image";
    let mut runtime = SynchronousRuntime::new(with_read_file(json!({"images": "native"})));
    let first_completion = runtime.start_turn(turn_id, "look at the picture");
    let calls = vec![tool_call(
        "call-read-image",
        "read_file",
        json!({"path": "picture.png"}),
    )];
    let read = runtime
        .complete_with_tool_calls(
            turn_id,
            &first_completion,
            &calls,
            [runtime_tool(
                "file_system.read_file",
                json!({"path": "picture.png"}),
            )],
        )
        .only_action();
    let read_result = image_read_result(&read, "/workspace/picture.png");

    let next_completion = runtime
        .apply(
            read_result.clone(),
            running(turn_id)
                .dispatch(llm_call(1))
                .observe_completed_tool_result(&read, &read_result, 1),
        )
        .only_action();
    runtime.assert_last_model_message_update(
        &next_completion,
        "append",
        &[
            model_assistant_tool_calls(&calls),
            json!({
                "role": "tool",
                "tool_call_id": "call-read-image",
                "name": "read_file",
                "outcome": "success",
                "content": image_content("/workspace/picture.png"),
            }),
        ],
    );
    runtime.finish_turn_with_text(turn_id, &next_completion, "a picture");
}

/// The `tool_succeeded` input of a `read_file` call on the image at `path`.
pub(super) fn image_read_result(action: &Value, path: &str) -> Value {
    json!({
        "type": "tool_succeeded",
        "action_id": action["action_id"],
        "call_id": action["call_id"],
        "result": {
            "type": "success",
            "content": image_content(path),
            "structured_content": image_output(path),
        },
    })
}

///
/// *Prepare*: A turn's model reads a first picture with `read_file`, the next request is
/// accepted and reads a second picture, and the completion after it is in flight.
/// *Do*: The provider rejects that request for good because of an image, then the user sends
/// another message.
/// *Assert*: The next request carries a note in place of the second picture, which no
/// accepted request held, so it does not fail every later turn; the first picture, which
/// an accepted request held, and the turn's other messages stay.
///
#[test]
fn an_image_refusal_replaces_the_images_read_since_the_last_answer_with_a_note() {
    let second = json!([
        {"type": "text", "text": image_output("second.png").to_string()},
        {"type": "text", "text": REJECTED_IMAGE_NOTE},
    ]);

    assert_request_after_rejection("completion_image_rejected", second);
}

///
/// *Prepare*: As above.
/// *Do*: The provider rejects that request for good for another reason, such as too many
/// images or a tool schema it refuses, then the user sends another message.
/// *Assert*: The next request still holds both pictures: nothing ties the refusal to them.
///
#[test]
fn another_refusal_keeps_the_images_read_since_the_last_answer() {
    assert_request_after_rejection("completion_rejected", image_content("second.png"));
}

///
/// *Prepare*: A turn has completed, then a context message brings a picture and an embedded
/// image resource while the session is idle, and the next turn's first request is in flight.
/// *Do*: The provider rejects that request for good because of an image, then the user sends
/// another message.
/// *Assert*: The next request carries notes in place of both images, which came before the
/// turn's message, and the rejected-input note in place of that message.
///
#[test]
fn an_image_refusal_replaces_an_image_that_reached_the_context_before_the_turn() {
    assert_context_image_refused(true, true);
}

///
/// *Prepare*: As above, in a session whose model never answered: the images arrive before
/// the first turn.
/// *Do*, *Assert*: As above.
///
#[test]
fn an_image_refusal_replaces_an_image_that_reached_the_context_before_the_first_turn() {
    assert_context_image_refused(false, true);
}

///
/// *Prepare*: As in the first case, but an empty context input starts the turn on the waiting
/// context, as a notification wake does, so the turn has no message of its own.
/// *Do*, *Assert*: As above, without a rejected-input note.
///
#[test]
fn an_image_refusal_replaces_the_images_of_a_turn_started_without_a_message() {
    assert_context_image_refused(true, false);
}

/// Sends a context message holding a picture and an embedded image resource, after a
/// completed turn when `after_an_answer`; starts a turn with a user message, or with an empty
/// context input unless `with_a_message`; rejects its request because of an image; starts
/// another turn, and checks its request holds notes in place of the images and the message.
fn assert_context_image_refused(after_an_answer: bool, with_a_message: bool) {
    // Prepare
    let earlier_turn_id = "turn-before-context-image";
    let turn_id = "turn-context-image-rejected";
    let next_turn_id = "turn-after-context-image";
    let uri = "file:///workspace/picture.png";
    let mut runtime = SynchronousRuntime::new(config());
    let mut expected = vec![model_system()];
    if after_an_answer {
        let earlier = runtime.start_turn(earlier_turn_id, "first request");
        runtime.finish_turn_with_text(earlier_turn_id, &earlier, "first answer");
        expected.push(model_user_text("first request"));
        expected.push(model_assistant_text("first answer"));
    }
    runtime.apply(
        json!({
            "type": "context_message",
            "content": [
                {"type": "image", "data": PNG_BASE64, "mimeType": "image/png"},
                {"type": "resource", "resource": {"uri": uri, "mimeType": "image/png", "blob": PNG_BASE64}},
            ],
        }),
        idle(),
    );
    let (start, started) = if with_a_message {
        (
            user_message(turn_id, "describe the picture", "queue"),
            turn_started(turn_id, "describe the picture"),
        )
    } else {
        (
            json!({"type": "context_input", "turn_id": turn_id, "mode": "queue"}),
            json!({"type": "turn_started", "turn_id": turn_id, "content": [], "input_kind": "context"}),
        )
    };
    let rejected = runtime
        .apply(
            start,
            running(turn_id).dispatch(llm_call(0)).observe(started),
        )
        .only_action();
    let error = json!({
        "code": "completion_image_rejected",
        "message": "the provider refused the request",
        "retryable": false,
        "details": {"status_code": 400},
    });

    // Do
    runtime.apply(
        completion_failed(&rejected, &error),
        failed(turn_id, error.clone())
            .observe(failed_candidate(turn_id, &rejected, &error))
            .observe(turn_failed(turn_id, &error)),
    );
    runtime
        .apply(
            user_message(next_turn_id, "continue", "queue"),
            running(next_turn_id)
                .dispatch(llm_call(0))
                .observe(turn_started(next_turn_id, "continue")),
        )
        .only_action();

    // Assert
    expected.push(json!({
        "role": "user",
        "content": [
            {"type": "text", "text": REJECTED_IMAGE_NOTE},
            {"type": "text", "text": format!("{REJECTED_IMAGE_NOTE} [resource: {uri}]")},
        ],
        "context": true,
    }));
    if with_a_message {
        expected.push(rejected_input_note());
    }
    expected.push(model_user_text("continue"));
    let (messages, _) = runtime.last_model_request();
    assert_json_subset(&Value::Array(expected), &Value::Array(messages.to_vec()));
}

///
/// *Prepare*: A session imported with history whose last answer holds a picture, as a
/// post-agent Hook or an import can leave it, and a turn's first request is in flight.
/// *Do*: The provider rejects that request because of an image, then the user sends another
/// message.
/// *Assert*: The next request carries a note in place of the answer's picture: no request
/// held it before the rejected one.
///
#[test]
fn an_image_refusal_replaces_an_image_in_the_last_answer() {
    // Prepare
    let turn_id = "turn-answer-image-rejected";
    let next_turn_id = "turn-after-answer-image";
    let image: ContentBlock = serde_json::from_value(
        json!({"type": "image", "data": PNG_BASE64, "mimeType": "image/png"}),
    )
    .expect("image block parses");
    let mut runtime = SynchronousRuntime::new_with_history(
        config(),
        vec![
            Message::user_text("draw it"),
            Message::assistant(vec![AssistantPart::Content(image)]),
        ],
    );
    let rejected = runtime
        .apply(
            user_message(turn_id, "describe it", "queue"),
            running(turn_id)
                .dispatch(llm_call(0))
                .observe(turn_started(turn_id, "describe it")),
        )
        .only_action();
    let error = json!({
        "code": "completion_image_rejected",
        "message": "the provider refused the request",
        "retryable": false,
        "details": {"status_code": 400},
    });

    // Do
    runtime.apply(
        completion_failed(&rejected, &error),
        failed(turn_id, error.clone())
            .observe(failed_candidate(turn_id, &rejected, &error))
            .observe(turn_failed(turn_id, &error)),
    );
    runtime
        .apply(
            user_message(next_turn_id, "continue", "queue"),
            running(next_turn_id)
                .dispatch(llm_call(0))
                .observe(turn_started(next_turn_id, "continue")),
        )
        .only_action();

    // Assert
    let (messages, _) = runtime.last_model_request();
    assert_json_subset(
        &json!([
            model_system(),
            model_user_text("draw it"),
            model_assistant_text(REJECTED_IMAGE_NOTE),
            rejected_input_note(),
            model_user_text("continue"),
        ]),
        &Value::Array(messages.to_vec()),
    );
}

/// Runs a turn whose model reads `first.png` then `second.png`, rejects the request after
/// the second read with `code`, starts the next turn, and checks its request holds
/// `second_content` as the second read's result.
fn assert_request_after_rejection(code: &str, second_content: Value) {
    // Prepare
    let turn_id = "turn-read-rejected-image";
    let next_turn_id = "turn-after-rejected-image";
    let mut runtime = SynchronousRuntime::new(with_read_file(json!({"images": "native"})));
    let mut completion = runtime.start_turn(turn_id, "compare the pictures");
    let mut calls = Vec::new();
    for (iteration, path) in [(1, "first.png"), (2, "second.png")] {
        let call = vec![tool_call(
            &format!("call-read-{path}"),
            "read_file",
            json!({"path": path}),
        )];
        let read = runtime
            .complete_with_tool_calls(
                turn_id,
                &completion,
                &call,
                [runtime_tool("file_system.read_file", json!({"path": path}))],
            )
            .only_action();
        let result = image_read_result(&read, path);
        completion = runtime
            .apply(
                result.clone(),
                running(turn_id)
                    .dispatch(llm_call(iteration))
                    .observe_completed_tool_result(&read, &result, 1),
            )
            .only_action();
        calls.push(call);
    }
    let error = json!({
        "code": code,
        "message": "the provider refused the request",
        "retryable": false,
        "details": {"status_code": 400},
    });

    // Do
    runtime.apply(
        completion_failed(&completion, &error),
        failed(turn_id, error.clone())
            .observe(failed_candidate(turn_id, &completion, &error))
            .observe(turn_failed(turn_id, &error)),
    );
    runtime
        .apply(
            user_message(next_turn_id, "continue", "queue"),
            running(next_turn_id)
                .dispatch(llm_call(0))
                .observe(turn_started(next_turn_id, "continue")),
        )
        .only_action();

    // Assert
    let tool_message = |path: &str, content: Value| {
        json!({
            "role": "tool",
            "tool_call_id": format!("call-read-{path}"),
            "name": "read_file",
            "outcome": "success",
            "content": content,
        })
    };
    let (messages, _) = runtime.last_model_request();
    assert_json_subset(
        &json!([
            model_system(),
            model_user_text("compare the pictures"),
            model_assistant_tool_calls(&calls[0]),
            tool_message("first.png", image_content("first.png")),
            model_assistant_tool_calls(&calls[1]),
            tool_message("second.png", second_content),
            model_user_text("continue"),
        ]),
        &Value::Array(messages.to_vec()),
    );
}

/// AC6.
/// *Prepare*: Direct `read_file` results: the unchanged text output, the image metadata
/// with its image, then shapes that mix or drop fields of the two.
/// *Do*: Return each one to a fresh Session as a successful Runtime built-in result.
/// *Assert*: The text and image outputs are committed as successes; the mixed and
/// incomplete shapes become the Core-owned output schema failure.
#[test]
fn ac6_read_file_output_schema_accepts_text_and_image_and_rejects_mixed_shapes() {
    let text_output = json!({
        "path": "picture.png",
        "content": "content",
        "file_size_bytes": 7,
        "returned_bytes": 7,
        "offset": 0,
        "lines_read": 1,
        "was_truncated": false,
    });
    let mut image_with_content = image_output("picture.png");
    image_with_content["content"] = json!("content");
    let mut image_without_mime_type = image_output("picture.png");
    image_without_mime_type
        .as_object_mut()
        .unwrap()
        .remove("mime_type");
    let cases = [
        ("text output", text_output, json!([]), true),
        (
            "image output",
            image_output("picture.png"),
            image_content("picture.png"),
            true,
        ),
        (
            "image output with content",
            image_with_content,
            image_content("picture.png"),
            false,
        ),
        (
            "image output without mime_type",
            image_without_mime_type,
            image_content("picture.png"),
            false,
        ),
    ];

    for (case, structured_content, content, accepted) in cases {
        let committed = committed_read_file_result(json!({
            "type": "success",
            "content": content,
            "structured_content": structured_content,
        }));

        if accepted {
            assert_eq!(committed["type"], "success", "{case}: {committed}");
            assert_eq!(
                committed["structured_content"], structured_content,
                "{case}"
            );
        } else {
            assert_eq!(committed["type"], "failure", "{case}: {committed}");
            assert_eq!(
                committed["error"]["code"], "runtime_builtin_output_schema_mismatch",
                "{case}"
            );
        }
    }
}

/// AC7.
/// *Prepare*: Sessions that declare native `read_file` images, alone and with extracted
/// document text, for a model that reads images.
/// *Do*: Compile their tools and select the direct `read_file` definition and the
/// `tools.file_system.read_file` declaration.
/// *Assert*: The direct description still ends with the image sentence; the declaration a
/// program calls ends with the sentence that an image read returns its media type and size.
#[test]
fn ac7_programmatic_read_file_describes_the_image_media_type_and_size() {
    let descriptions = |config: &HarnessConfig| {
        let tools = crate::core::tools::resolved::ResolvedTools::compile(config)
            .expect("the configuration compiles");
        let direct = tools
            .top_level_tools()
            .iter()
            .find(|tool| tool.name == "read_file")
            .expect("Core exposes read_file directly")
            .description
            .clone();
        let programmatic = tools
            .program_descriptors()
            .iter()
            .find(|tool| {
                tool.programmatic_name.namespace == "file_system"
                    && tool.programmatic_name.name == "read_file"
            })
            .expect("Core declares tools.file_system.read_file")
            .description
            .clone();
        (direct, programmatic)
    };

    let native_images = descriptions(&with_read_file(json!({"images": "native"})));
    let documents_and_native_images = descriptions(&with_read_file(
        json!({"documents": "extracted_text", "images": "native"}),
    ));

    assert_eq!(
        native_images,
        (
            format!(
                "{READ_FILE_TEXT_DESCRIPTION} An image file returns the image itself. `offset` and `limit` do not apply to an image file."
            ),
            format!(
                "{READ_FILE_TEXT_DESCRIPTION} An image file returns its media type and size. `offset` and `limit` do not apply to an image file."
            ),
        )
    );
    assert_eq!(
        documents_and_native_images,
        (
            format!(
                "{READ_FILE_TEXT_DESCRIPTION} {READ_FILE_DOCUMENTS} An image file returns the image itself. `offset` and `limit` do not apply to an image file."
            ),
            format!(
                "{READ_FILE_TEXT_DESCRIPTION} {READ_FILE_DOCUMENTS} An image file returns its media type and size. `offset` and `limit` do not apply to an image file."
            ),
        )
    );
}

/// The text Core adds before the call it makes again after an unreadable image.
const UNREADABLE_IMAGE_FEEDBACK: &str = "<system>The model provider could not read an image, so the images added since your last reply were removed. Go on without them, and say that an image could not be read.</system>";

fn continuing_runtime() -> SynchronousRuntime {
    let mut value = serde_json::to_value(with_read_file(json!({"images": "native"}))).unwrap();
    value["settings"]["turn"]["continue_after_unreadable_image"] = json!(true);
    SynchronousRuntime::new(serde_json::from_value(value).expect("the setting deserializes"))
}

/// Calls `read_file` on `path` from the reply to `completion`, the model's call number
/// `iteration`, and returns the next completion.
fn read_image(
    runtime: &mut SynchronousRuntime,
    turn_id: &str,
    completion: &Value,
    path: &str,
    iteration: u64,
) -> Value {
    let call = vec![tool_call(
        &format!("call-read-{path}"),
        "read_file",
        json!({"path": path}),
    )];
    let read = runtime
        .complete_with_tool_calls(
            turn_id,
            completion,
            &call,
            [runtime_tool("file_system.read_file", json!({"path": path}))],
        )
        .only_action();
    let result = image_read_result(&read, path);
    runtime
        .apply(
            result.clone(),
            running(turn_id)
                .dispatch(llm_call(iteration))
                .observe_completed_tool_result(&read, &result, 1),
        )
        .only_action()
}

fn refusal(code: &str) -> Value {
    json!({
        "code": code,
        "message": "the provider refused the request",
        "retryable": false,
        "details": {"status_code": 400},
    })
}

/// Refuses `completion` for an unreadable image and returns the call Core makes again. It
/// counts no iteration: the refused call returned no reply.
fn refused_then_called_again(
    runtime: &mut SynchronousRuntime,
    turn_id: &str,
    completion: &Value,
    iteration: u64,
) -> Value {
    let again = runtime
        .apply(
            completion_failed(completion, &refusal("completion_image_rejected")),
            running(turn_id).dispatch(llm_call(iteration)).observe(
                agent_completion_candidate_discarded(turn_id, completion, "retry"),
            ),
        )
        .only_action();
    assert_ne!(again["action_id"], completion["action_id"]);
    again
}

fn fails_the_turn(runtime: &mut SynchronousRuntime, turn_id: &str, completion: &Value, code: &str) {
    let error = refusal(code);
    runtime.apply(
        completion_failed(completion, &error),
        failed(turn_id, error.clone())
            .observe(failed_candidate(turn_id, completion, &error))
            .observe(turn_failed(turn_id, &error)),
    );
}

/// The content of each tool message in the last model request.
fn tool_contents(runtime: &SynchronousRuntime) -> Vec<Value> {
    let (messages, _) = runtime.last_model_request();
    messages
        .iter()
        .filter(|message| message["role"] == "tool")
        .map(|message| message["content"].clone())
        .collect()
}

fn noted_content(path: &str) -> Value {
    json!([
        {"type": "text", "text": image_output(path).to_string()},
        {"type": "text", "text": REJECTED_IMAGE_NOTE},
    ])
}

/// *Prepare*: A session that continues after an unreadable image, whose model read a picture
/// that a request carried and the provider accepted, then a second one.
/// *Do*: The provider refuses the next request for the image, and accepts the call made again.
/// *Assert*: The same turn calls the model again and completes: the second picture is a note,
/// the first one stays, and a note says an image could not be read.
#[test]
fn an_unreadable_image_is_replaced_and_the_turn_goes_on() {
    let turn_id = "turn-continue-after-image";
    let mut runtime = continuing_runtime();
    let completion = runtime.start_turn(turn_id, "compare the pictures");
    let completion = read_image(&mut runtime, turn_id, &completion, "first.png", 1);
    let completion = read_image(&mut runtime, turn_id, &completion, "second.png", 2);

    let usage = runtime.inspection_value()["token_usage"].clone();

    let again = refused_then_called_again(&mut runtime, turn_id, &completion, 2);

    // The refused call returned no usage, so it adds none.
    assert_ne!(usage, Value::Null);
    assert_eq!(runtime.inspection_value()["token_usage"], usage);
    assert_eq!(
        tool_contents(&runtime),
        [image_content("first.png"), noted_content("second.png")]
    );
    let (messages, _) = runtime.last_model_request();
    assert_json_subset(
        &model_user_text(UNREADABLE_IMAGE_FEEDBACK),
        messages.last().expect("the request holds messages"),
    );
    runtime.finish_turn_with_text(turn_id, &again, "done without it");
}

/// *Prepare*: As above, after one refusal the model reads another unreadable picture.
/// *Do*: The provider refuses that request too, then the call made again.
/// *Assert*: Each new call follows the replacement of an image the refused request held. The
/// call made after the second one holds no image added since the last reply, so its refusal
/// replaces nothing and fails the turn: no loop, whatever the provider answers.
#[test]
fn two_unreadable_images_in_one_turn_never_loop() {
    let turn_id = "turn-two-unreadable-images";
    let mut runtime = continuing_runtime();
    let completion = runtime.start_turn(turn_id, "read the pictures");
    let completion = read_image(&mut runtime, turn_id, &completion, "first.png", 1);
    let completion = refused_then_called_again(&mut runtime, turn_id, &completion, 1);
    let completion = read_image(&mut runtime, turn_id, &completion, "second.png", 2);
    let completion = refused_then_called_again(&mut runtime, turn_id, &completion, 2);
    assert_eq!(
        tool_contents(&runtime),
        [noted_content("first.png"), noted_content("second.png")]
    );

    fails_the_turn(
        &mut runtime,
        turn_id,
        &completion,
        "completion_image_rejected",
    );
}

/// *Prepare*: A session that continues after an unreadable image, with no image in context.
/// *Do*: The provider refuses the first request for an image.
/// *Assert*: Nothing was replaced, so the turn fails after one call.
#[test]
fn a_refusal_that_replaces_no_image_fails_the_turn() {
    let turn_id = "turn-nothing-to-replace";
    let mut runtime = continuing_runtime();
    let completion = runtime.start_turn(turn_id, "no picture here");

    fails_the_turn(
        &mut runtime,
        turn_id,
        &completion,
        "completion_image_rejected",
    );
}

/// *Prepare*: A session that continues after an unreadable image, and a read picture.
/// *Do*: The provider refuses the request for another reason.
/// *Assert*: The turn fails, as without the setting.
#[test]
fn another_refusal_still_fails_a_turn_that_would_continue_after_an_image() {
    let turn_id = "turn-other-refusal";
    let mut runtime = continuing_runtime();
    let completion = runtime.start_turn(turn_id, "read the picture");
    let completion = read_image(&mut runtime, turn_id, &completion, "first.png", 1);

    fails_the_turn(&mut runtime, turn_id, &completion, "completion_rejected");
}

/// *Prepare*: A session that continues after an unreadable image, whose model reads a broken
/// picture again each time it is called again.
/// *Do*: The provider refuses each request that holds it.
/// *Assert*: The turn calls the model again three times, then fails on the fourth refusal,
/// also after a restore: the checkpoint keeps the count, and omits it while it is zero.
#[test]
fn a_turn_calls_again_at_most_three_times_after_unreadable_images() {
    let turn_id = "turn-image-read-again-and-again";
    let mut runtime = continuing_runtime();
    let mut completion = runtime.start_turn(turn_id, "read the picture");
    assert_eq!(
        runtime.checkpoint_value()["turn"].get("unreadable_image_retries"),
        None
    );
    for iteration in 1..=3 {
        completion = read_image(&mut runtime, turn_id, &completion, "broken.png", iteration);
        completion = refused_then_called_again(&mut runtime, turn_id, &completion, iteration);
    }
    let completion = read_image(&mut runtime, turn_id, &completion, "broken.png", 4);

    assert_eq!(
        runtime.checkpoint_value()["turn"]["unreadable_image_retries"],
        3
    );
    let restored = runtime.preview_observations(completion_failed(
        &completion,
        &refusal("completion_image_rejected"),
    ));
    assert_eq!(restored[1]["type"], "turn_failed");
    fails_the_turn(
        &mut runtime,
        turn_id,
        &completion,
        "completion_image_rejected",
    );
}

/// *Prepare*: A session saved before the Runtime reported unreadable images: a turn read a
/// broken picture and failed under `model_stream_failed`, which kept the picture.
/// *Do*: The next turn's request is refused, now under the image code, then a third turn.
/// *Assert*: One more turn is lost, and the third one's request holds no image.
#[test]
fn a_session_saved_with_an_unreadable_image_recovers_after_one_failed_turn() {
    let turn_id = "turn-saved-before";
    let mut runtime = SynchronousRuntime::new(with_read_file(json!({"images": "native"})));
    let completion = runtime.start_turn(turn_id, "read the picture");
    let completion = read_image(&mut runtime, turn_id, &completion, "broken.png", 1);
    fails_the_turn(&mut runtime, turn_id, &completion, "model_stream_failed");

    for (turn_id, message) in [("turn-lost", "go on"), ("turn-recovered", "go on again")] {
        let completion = runtime
            .apply(
                user_message(turn_id, message, "queue"),
                running(turn_id)
                    .dispatch(llm_call(0))
                    .observe(turn_started(turn_id, message)),
            )
            .only_action();
        if turn_id == "turn-lost" {
            fails_the_turn(
                &mut runtime,
                turn_id,
                &completion,
                "completion_image_rejected",
            );
        }
    }

    assert_eq!(tool_contents(&runtime), [noted_content("broken.png")]);
}

/// *Prepare*: As above, resumed with the setting on.
/// *Do*: The next turn's request is refused under the image code.
/// *Assert*: The same turn calls the model again, its request holding no image.
#[test]
fn a_session_saved_with_an_unreadable_image_goes_on_in_the_same_turn_when_set_to() {
    let turn_id = "turn-saved-before-continues";
    let next_turn_id = "turn-resumed";
    let mut runtime = continuing_runtime();
    let completion = runtime.start_turn(turn_id, "read the picture");
    let completion = read_image(&mut runtime, turn_id, &completion, "broken.png", 1);
    fails_the_turn(&mut runtime, turn_id, &completion, "model_stream_failed");
    let completion = runtime
        .apply(
            user_message(next_turn_id, "go on", "queue"),
            running(next_turn_id)
                .dispatch(llm_call(0))
                .observe(turn_started(next_turn_id, "go on")),
        )
        .only_action();

    let again = refused_then_called_again(&mut runtime, next_turn_id, &completion, 0);

    assert_eq!(tool_contents(&runtime), [noted_content("broken.png")]);
    runtime.finish_turn_with_text(next_turn_id, &again, "done without it");
}
