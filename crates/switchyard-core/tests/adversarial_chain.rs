// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Adversarial tests for chain ordering, failure propagation, and lifecycle rollback.

mod support;

use std::sync::Arc;

use serde_json::json;
use support::{
    backend, request_processor, response_processor, BackendObservedModel, EventLog, Failures,
    TestBackend, TestRequestProcessor, TestResponseProcessor,
};
use switchyard_core::{
    ChatRequest, ChatResponse, ProxyContext, RequestId, Result, Switchyard, SwitchyardError,
};

// Builds the minimal OpenAI Chat request used by chain tests.
fn openai_request(model: &str) -> ChatRequest {
    ChatRequest::openai_chat(json!({
        "model": model,
        "messages": [],
    }))
}

// Verifies request processor failures stop backend and response processing.
#[tokio::test]
async fn request_processor_failure_short_circuits_the_rest_of_the_chain() {
    let log = EventLog::default();
    let switchyard = Switchyard::builder()
        .request_processor(request_processor("request-a", log.clone(), Some("after-a")))
        .request_processor(Arc::new(TestRequestProcessor {
            name: "request-b",
            log: log.clone(),
            model: Some("after-b"),
            failures: Failures {
                process: true,
                ..Failures::default()
            },
        }))
        .backend(backend("backend", log.clone()))
        .response_processor(response_processor("response", log.clone()))
        .build();

    let error = match switchyard.call(openai_request("client-model")).await {
        Ok(_) => panic!("request processor failure should abort the chain"),
        Err(error) => error,
    };

    assert!(matches!(error, SwitchyardError::Processor(_)));
    assert_eq!(log.values(), ["process:request-a", "process:request-b"]);
}

// Verifies response processor failures happen after backend execution and then stop the chain.
#[tokio::test]
async fn response_processor_failure_short_circuits_the_chain() {
    let log = EventLog::default();
    let switchyard = Switchyard::builder()
        .request_processor(request_processor(
            "request",
            log.clone(),
            Some("routed-model"),
        ))
        .backend(backend("backend", log.clone()))
        .response_processor(Arc::new(TestResponseProcessor {
            name: "response",
            log: log.clone(),
            failures: Failures {
                process: true,
                ..Failures::default()
            },
        }))
        .build();

    let error = match switchyard.call(openai_request("client-model")).await {
        Ok(_) => panic!("response processor failure should abort the chain"),
        Err(error) => error,
    };

    assert!(matches!(error, SwitchyardError::Processor(_)));
    assert_eq!(
        log.values(),
        ["process:request", "call:backend", "process:response"]
    );
}

// Verifies the backend observes the processed request and can write typed context.
#[tokio::test]
async fn backend_borrows_the_processed_request_and_context_survives_the_call() -> Result<()> {
    let log = EventLog::default();
    let switchyard = Switchyard::builder()
        .request_processor(request_processor(
            "request",
            log.clone(),
            Some("routed-model"),
        ))
        .backend(backend("backend", log.clone()))
        .build();
    let mut ctx = ProxyContext::with_request_id(RequestId::from_static("req-1"));

    let response = switchyard
        .call_with_context(&mut ctx, openai_request("client-model"))
        .await?;

    let observed = match ctx.get::<BackendObservedModel>() {
        Some(observed) => observed,
        None => panic!("backend should write typed context"),
    };
    assert_eq!(observed.0, "routed-model");
    match response {
        ChatResponse::OpenAiCompletion(body) => {
            assert_eq!(body.body()["model"], "routed-model");
            assert_eq!(body.body()["request_type"], "OpenAiChat");
        }
        other => panic!("unexpected response: {other:?}"),
    }
    Ok(())
}

// Verifies response-pipeline startup failure rolls back backend and request processors.
#[tokio::test]
async fn startup_failure_in_response_pipeline_rolls_back_started_components() {
    let log = EventLog::default();
    let switchyard = Switchyard::builder()
        .request_processor(request_processor("request-a", log.clone(), None))
        .request_processor(request_processor("request-b", log.clone(), None))
        .backend(backend("backend", log.clone()))
        .response_processor(Arc::new(TestResponseProcessor {
            name: "response",
            log: log.clone(),
            failures: Failures {
                startup: true,
                ..Failures::default()
            },
        }))
        .build();

    let error = match switchyard.startup().await {
        Ok(_) => panic!("response startup failure should abort startup"),
        Err(error) => error,
    };

    assert!(matches!(error, SwitchyardError::Processor(_)));
    assert_eq!(
        log.values(),
        [
            "startup:request-a",
            "startup:request-b",
            "startup:backend",
            "startup:response",
            "shutdown:backend",
            "shutdown:request-b",
            "shutdown:request-a",
        ]
    );
}

// Verifies backend startup failure rolls back already-started request processors.
#[tokio::test]
async fn backend_startup_failure_rolls_back_the_request_pipeline() {
    let log = EventLog::default();
    let switchyard = Switchyard::builder()
        .request_processor(request_processor("request-a", log.clone(), None))
        .request_processor(request_processor("request-b", log.clone(), None))
        .backend(Arc::new(TestBackend {
            name: "backend",
            log: log.clone(),
            failures: Failures {
                startup: true,
                ..Failures::default()
            },
        }))
        .response_processor(response_processor("response", log.clone()))
        .build();

    let error = match switchyard.startup().await {
        Ok(_) => panic!("backend startup failure should abort startup"),
        Err(error) => error,
    };

    assert!(matches!(error, SwitchyardError::Backend(_)));
    assert_eq!(
        log.values(),
        [
            "startup:request-a",
            "startup:request-b",
            "startup:backend",
            "shutdown:request-b",
            "shutdown:request-a",
        ]
    );
}

// Verifies shutdown keeps going after failures and returns the first error.
#[tokio::test]
async fn shutdown_runs_every_component_even_when_earlier_shutdowns_fail() {
    let log = EventLog::default();
    let switchyard = Switchyard::builder()
        .request_processor(Arc::new(TestRequestProcessor {
            name: "request",
            log: log.clone(),
            model: None,
            failures: Failures {
                shutdown: true,
                ..Failures::default()
            },
        }))
        .backend(Arc::new(TestBackend {
            name: "backend",
            log: log.clone(),
            failures: Failures {
                shutdown: true,
                ..Failures::default()
            },
        }))
        .response_processor(Arc::new(TestResponseProcessor {
            name: "response",
            log: log.clone(),
            failures: Failures {
                shutdown: true,
                ..Failures::default()
            },
        }))
        .build();

    let error = match switchyard.shutdown().await {
        Ok(_) => panic!("shutdown should surface the first failure"),
        Err(error) => error,
    };

    assert!(matches!(error, SwitchyardError::Processor(_)));
    assert_eq!(
        log.values(),
        ["shutdown:response", "shutdown:backend", "shutdown:request"]
    );
}
