//! SkyCUA-27B: a computer-use policy over an unmodified Qwen3.8-27B trunk.
//! Given a task and a screenshot it returns one GUI action. Nothing here
//! performs the action.
//!
//! The policy is an install's `policy/` folder. The **fast** route reads the
//! action from the hidden states of one prefix, with a LoRA beside the trunk
//! and small heads after it. The **slow** route is the plain trunk writing a
//! tool call, with none of this loaded into it. An open that does not go
//! through [`SkyCua`] never looks at the folder and is the plain trunk.
//!
//! Facts, gates and the upstream revision: `docs/SKYCUA.md`.

pub mod actions;
mod agent;
mod engine;
mod heads;
mod lora;
mod policy;
mod prompt;
#[cfg(test)]
mod protocol_tests;
#[cfg(test)]
mod tests;
mod text;
mod tools;
pub mod types;

pub use agent::{info, CuaPolicy};
pub use engine::SkyCua;
pub use policy::POLICY_DIR;
