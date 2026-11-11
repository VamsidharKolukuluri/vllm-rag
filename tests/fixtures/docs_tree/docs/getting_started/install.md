---
hide:
  - toc
---

# Installation { #install }

![logo](../assets/logo.png){ align="center" width="60%" }

vLLM supports several platforms. See [quantization](../features/quantization.md#fp8) and the
[engine arguments][vllm.EngineArgs] as well as [vllm.LLM][].

=== "pip"

    --8<-- "docs/getting_started/install.inc.md:pip"

=== "Docker"

    !!! warning "Shared memory"
        Pass `--ipc=host` to the container.

        ```bash
        docker run --ipc=host vllm/vllm-openai:latest
        ```

??? code "Sampling params"

    ```python
    --8<-- "vllm/sampling.py:params"
    ```

!!! note
    The source of truth is [gh-file:vllm/sampling.py](gh-file:vllm/sampling.py), see also [gh-pr:1234](gh-pr:1234).

;--8<-- "this/is/escaped.md"

--8<-- "docs/missing_partial.inc.md"

--8<-- "gen:engine-args"

<div class="grid" markdown>
Rendered grid text
</div>
