#!/usr/bin/env python3
import sys, time, numpy as np
try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    from tflite_runtime.interpreter import Interpreter

path = sys.argv[1]
RUNS = int(sys.argv[2]) if len(sys.argv) > 2 else 50

it  = Interpreter(model_path=path, num_threads=4)
inp = it.get_input_details()[0]
try:    it.resize_tensor_input(inp['index'], [26, 160, 160, 3])
except Exception: pass
it.allocate_tensors()
inp = it.get_input_details()[0]

print(f'\n{path}')
print(f'  input  {list(inp["shape"])}  {np.dtype(inp["dtype"]).name}')
for o in it.get_output_details():
    print(f'  output {list(o["shape"])}  {np.dtype(o["dtype"]).name}')

rng = np.random.default_rng(0)
x = rng.random(tuple(inp['shape'])).astype('float32')
if inp['dtype'] == np.int8:
    sc, zp = inp['quantization']
    x = np.clip(np.round(x/sc + zp), -128, 127).astype(np.int8)
else:
    x = x.astype(inp['dtype'])

for _ in range(10):
    it.set_tensor(inp['index'], x); it.invoke()

t = []
for _ in range(RUNS):
    t0 = time.perf_counter()
    it.set_tensor(inp['index'], x); it.invoke()
    t.append((time.perf_counter() - t0) * 1e3)
t = np.array(t)
print(f'  {RUNS} runs, 26 slots each, 4 threads')
print(f'  mean {t.mean():7.2f} ms   sd {t.std():6.2f}   '
      f'p95 {np.percentile(t,95):7.2f}   min {t.min():7.2f}')
print(f'  -> {1000/t.mean():.1f} kits/s')
