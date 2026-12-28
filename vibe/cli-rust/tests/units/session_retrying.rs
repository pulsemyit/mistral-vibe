//! The loading label follows the provider retry of the session state.

use serde_json::{json, Value};
use vibe_rs::app::Status;
use vibe_rs::session_state::sync_retrying_label;

use crate::support::with_status;

#[test]
fn a_wait_for_the_network_is_named_until_it_ends() {
    let mut app = with_status(Status::Generating {
        since: vibe_rs::clock::now(),
    });
    let mut label_for = |retrying: Value| {
        let state = json!({"eventId": 1, "session": {"id": "s"}, "retrying": retrying});
        sync_retrying_label(&mut app, &serde_json::from_value(state).unwrap());
        app.view.loading.label().to_owned()
    };

    let waiting = json!({"category": "connection", "detail": "Waiting for the network"});
    assert_eq!(label_for(waiting.clone()), "Waiting for the network");
    assert_eq!(label_for(json!({"detail": "HTTP 503"})), "Retrying");
    assert_eq!(label_for(waiting), "Waiting for the network");
    assert_eq!(label_for(Value::Null), "Generating");
}
