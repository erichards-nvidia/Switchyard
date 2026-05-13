// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared fixtures for Rust core integration-style tests.

#![allow(dead_code)]

use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use serde_json::json;
use switchyard_core::{
    ChatRequest, ChatRequestType, ChatResponse, LlmBackend, ProxyContext, RequestProcessor,
    ResponseProcessor, Result, SwitchyardError,
};

/// Static supported-format slice used by fixture backends.
pub static OPENAI_CHAT_ONLY: [ChatRequestType; 1] = [ChatRequestType::OpenAiChat];

/// Thread-safe ordered event log for asserting chain behavior.
#[derive(Clone, Default)]
pub struct EventLog(Arc<Mutex<Vec<String>>>);

impl EventLog {
    /// Appends one event to the shared log.
    pub fn push(&self, event: impl Into<String>) {
        match self.0.lock() {
            Ok(mut values) => values.push(event.into()),
            Err(_) => panic!("event log mutex poisoned"),
        }
    }

    /// Returns a snapshot of the recorded events.
    pub fn values(&self) -> Vec<String> {
        match self.0.lock() {
            Ok(values) => values.clone(),
            Err(_) => panic!("event log mutex poisoned"),
        }
    }
}

/// Failure toggles for fixture components.
#[derive(Clone, Copy, Default)]
pub struct Failures {
    pub startup: bool,
    pub process: bool,
    pub shutdown: bool,
}

/// Request processor fixture that records lifecycle calls and can rewrite models.
pub struct TestRequestProcessor {
    pub name: &'static str,
    pub log: EventLog,
    pub model: Option<&'static str>,
    pub failures: Failures,
}

#[async_trait]
impl RequestProcessor for TestRequestProcessor {
    async fn process(
        &self,
        _ctx: &mut ProxyContext,
        mut request: ChatRequest,
    ) -> Result<ChatRequest> {
        self.log.push(format!("process:{}", self.name));
        if self.failures.process {
            return Err(SwitchyardError::Processor(self.name.to_string()));
        }
        if let Some(model) = self.model {
            request.set_model(model);
        }
        Ok(request)
    }

    async fn startup(&self) -> Result<()> {
        self.log.push(format!("startup:{}", self.name));
        if self.failures.startup {
            return Err(SwitchyardError::Processor(self.name.to_string()));
        }
        Ok(())
    }

    async fn shutdown(&self) -> Result<()> {
        self.log.push(format!("shutdown:{}", self.name));
        if self.failures.shutdown {
            return Err(SwitchyardError::Processor(self.name.to_string()));
        }
        Ok(())
    }
}

/// Backend fixture that records lifecycle calls and echoes the observed model.
pub struct TestBackend {
    pub name: &'static str,
    pub log: EventLog,
    pub failures: Failures,
}

#[async_trait]
impl LlmBackend for TestBackend {
    fn supported_request_types(&self) -> &[ChatRequestType] {
        &OPENAI_CHAT_ONLY
    }

    async fn call(&self, ctx: &mut ProxyContext, request: &ChatRequest) -> Result<ChatResponse> {
        self.log.push(format!("call:{}", self.name));
        if self.failures.process {
            return Err(SwitchyardError::Backend(self.name.to_string()));
        }
        ctx.insert(BackendObservedModel(
            request.model().unwrap_or("<missing>").to_string(),
        ));
        Ok(ChatResponse::openai_completion(json!({
            "model": request.model(),
            "request_type": format!("{:?}", request.request_type()),
        })))
    }

    async fn startup(&self) -> Result<()> {
        self.log.push(format!("startup:{}", self.name));
        if self.failures.startup {
            return Err(SwitchyardError::Backend(self.name.to_string()));
        }
        Ok(())
    }

    async fn shutdown(&self) -> Result<()> {
        self.log.push(format!("shutdown:{}", self.name));
        if self.failures.shutdown {
            return Err(SwitchyardError::Backend(self.name.to_string()));
        }
        Ok(())
    }
}

/// Response processor fixture that records lifecycle calls.
pub struct TestResponseProcessor {
    pub name: &'static str,
    pub log: EventLog,
    pub failures: Failures,
}

#[async_trait]
impl ResponseProcessor for TestResponseProcessor {
    async fn process(
        &self,
        _ctx: &mut ProxyContext,
        response: ChatResponse,
    ) -> Result<ChatResponse> {
        self.log.push(format!("process:{}", self.name));
        if self.failures.process {
            return Err(SwitchyardError::Processor(self.name.to_string()));
        }
        Ok(response)
    }

    async fn startup(&self) -> Result<()> {
        self.log.push(format!("startup:{}", self.name));
        if self.failures.startup {
            return Err(SwitchyardError::Processor(self.name.to_string()));
        }
        Ok(())
    }

    async fn shutdown(&self) -> Result<()> {
        self.log.push(format!("shutdown:{}", self.name));
        if self.failures.shutdown {
            return Err(SwitchyardError::Processor(self.name.to_string()));
        }
        Ok(())
    }
}

/// Typed context marker for the model observed by the backend fixture.
pub struct BackendObservedModel(pub String);

/// Creates a non-failing request processor fixture.
pub fn request_processor(
    name: &'static str,
    log: EventLog,
    model: Option<&'static str>,
) -> Arc<dyn RequestProcessor> {
    Arc::new(TestRequestProcessor {
        name,
        log,
        model,
        failures: Failures::default(),
    })
}

/// Creates a non-failing backend fixture.
pub fn backend(name: &'static str, log: EventLog) -> Arc<dyn LlmBackend> {
    Arc::new(TestBackend {
        name,
        log,
        failures: Failures::default(),
    })
}

/// Creates a non-failing response processor fixture.
pub fn response_processor(name: &'static str, log: EventLog) -> Arc<dyn ResponseProcessor> {
    Arc::new(TestResponseProcessor {
        name,
        log,
        failures: Failures::default(),
    })
}
