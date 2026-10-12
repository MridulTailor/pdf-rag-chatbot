"""Hand-written retrieval questions and their expected Markdown sources."""

from dataclasses import dataclass


@dataclass(frozen=True)
class EvalQuestion:
    question: str
    expected_source: str


QUESTIONS = [
    EvalQuestion("How do I create a model repository for Triton?", "triton/getting_started/quickstart.md"),
    EvalQuestion("How do I send an inference request in the Triton quickstart?", "triton/getting_started/quickstart.md"),
    EvalQuestion("What are Triton's major features?", "triton/index.md"),
    EvalQuestion("How does Triton model configuration define inputs and outputs?", "triton/user_guide/model_configuration.md"),
    EvalQuestion("What is the structure of a Triton model repository?", "triton/user_guide/model_repository.md"),
    EvalQuestion("How does Triton's dynamic batcher work?", "triton/user_guide/batcher.md"),
    EvalQuestion("What is Triton's sequence batcher used for?", "triton/user_guide/scheduler.md"),
    EvalQuestion("How can Triton models be managed with explicit model control?", "triton/user_guide/model_management.md"),
    EvalQuestion("How do Triton ensembles connect multiple models?", "triton/user_guide/ensemble_models.md"),
    EvalQuestion("How do I use Triton's response cache?", "triton/user_guide/response_cache.md"),
    EvalQuestion("What is Triton's decoupled transaction policy?", "triton/user_guide/decoupled_models.md"),
    EvalQuestion("How can I collect metrics from Triton?", "triton/user_guide/metrics.md"),
    EvalQuestion("How does Triton tracing work?", "triton/user_guide/trace.md"),
    EvalQuestion("What are Triton backend model instances?", "triton/user_guide/model_execution.md"),
    EvalQuestion("How do Triton custom operations work?", "triton/user_guide/custom_operations.md"),
    EvalQuestion("What is the Triton binary data protocol extension?", "triton/protocol/extension_binary_data.md"),
    EvalQuestion("How does Triton shared memory support work?", "triton/protocol/extension_shared_memory.md"),
    EvalQuestion("How do Triton sequence requests work?", "triton/protocol/extension_sequence.md"),
    EvalQuestion("How can Triton handle request cancellation?", "triton/user_guide/request_cancellation.md"),
    EvalQuestion("What are common Triton debugging techniques?", "triton/user_guide/debugging_guide.md"),
    EvalQuestion("What hardware does TensorRT-LLM support?", "tensorrt-llm/source/supported-hardware.md"),
    EvalQuestion("How do I install or get started with TensorRT-LLM?", "tensorrt-llm/source/quick-start-guide.md"),
    EvalQuestion("What is the TensorRT-LLM overview?", "tensorrt-llm/source/overview.md"),
    EvalQuestion("How do I run a TensorRT-LLM server benchmark?", "tensorrt-llm/source/commands/trtllm-serve/run-benchmark-with-trtllm-serve.md"),
    EvalQuestion("How can I profile a TensorRT-LLM server with HTTP endpoints?", "tensorrt-llm/source/commands/trtllm-serve/run-benchmark-with-trtllm-serve.md"),
    EvalQuestion("What is quantization in TensorRT-LLM?", "tensorrt-llm/source/blogs/quantization-in-TRT-LLM.md"),
    EvalQuestion("How does TensorRT-LLM use speculative decoding?", "triton/tutorials/Feature_Guide/Speculative_Decoding/README.md"),
    EvalQuestion("How do I deploy an LLM with Triton and the TensorRT-LLM backend?", "triton/getting_started/llm.md"),
    EvalQuestion("What is disaggregated serving in TensorRT-LLM?", "tensorrt-llm/source/blogs/tech_blog/blog05_Disaggregated_Serving_in_TensorRT-LLM.md"),
    EvalQuestion("How can TensorRT-LLM optimize DeepSeek-R1 performance?", "tensorrt-llm/source/blogs/Best_perf_practice_on_DeepSeek-R1_in_TensorRT-LLM.md"),
]
