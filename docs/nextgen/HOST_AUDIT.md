# "0 computation on the host": the audit (2026-11-29)

`tools/host_audit.py` is a static inventory, not a proof: it lists which card entry points have a
strict-FPGA option and a placement report. Output (HEAD 2026-11-29):

```
tool                                   strict option  placement report 
tools/host_path_card.py                n/a (check)    no               
tools/kokoro_card.py                   NO             no               
tools/llm_card.py                      NO             no               
tools/needle3_card.py                  NO             no               
tools/needle_card.py                   NO             no               
tools/paddleocr_card.py                NO             yes              
tools/sd_card.py                       NO             no               
tools/yolox_graph.py                   yes            yes              
tools/diffusion_run.py                 yes            no               
tools/smolvla_split.py                 yes            no               
tools/r5_card_check.py                 n/a (check)    no               
tools/r8_card_check.py                 n/a (check)    no               
opentpu/host/chat.py                   yes            yes              
opentpu/vllm/worker.py                 yes            no               
6 model-run tools without a strict-FPGA option
```

Reading it: strict mode with a placement report exists for the YOLOX graph (`yolox_graph.py --strict-fpga`),
`otpu-chat --strict-fpga(-only)` and the vLLM worker. **Kokoro, SD, Needle / Needle 3, PaddleOCR-VL and `llm_card.py`
have no strict option**: their host work (tokenizers, prompts' sampling, RoPE / noise tables, Kokoro's phonemizer and
duration rounding, image decode) is real and documented in their docs, but no flag turns an unplaced
operator into an error. Closing this means giving each graph builder (`RG.Graph`) a per-op
placement record (every op is a card program already: the gaps are the host steps between programs).
Not done. The UNet buffer reuse (liveness-based aliasing in `RG.Graph`, 1.9 GiB at 512 px) is not done either.


## 2026-11-29 late: needle3 pick on the device
`tools/needle3_card.py` now declares the greedy pick as a device step (ARGMAX per logits row, `Graph.argmax_rows`); the engram index hash and the tokenizer stay on the host. `llm_card` (models without a resident decode loop) still picks on the host and says so.
