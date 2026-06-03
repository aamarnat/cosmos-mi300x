import ast
import sys

with open('scripts/run_inference.py', 'r') as f:
    source = f.read()
    tree = ast.parse(source)

# Check required functions exist
func_names = [node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]
required = ['parse_args', 'gpu_sync_time', 'load_and_preprocess_image', 'save_video_frames', 'run_inference_for_precision', 'main']
for fn in required:
    assert fn in func_names, f"Missing function: {fn}"

# Check success criteria strings appear in source
assert 'torch.cuda.synchronize()' in source, 'Missing gpu sync'
assert 'timings.json' in source, 'Missing timings.json save'
assert 'cosmos_fp16_ball_' in source or 'cosmos_{precision}_ball_' in source or "f'cosmos_{prec" in source or 'f"cosmos_{' in source, 'Missing video naming pattern'
assert 'OutOfMemory' in source or 'out of memory' in source, 'Missing OOM handling'
assert 'fp16' in source and 'bf16' in source, 'Missing dual precision'
assert 'torch.float16' in source and 'torch.bfloat16' in source, 'Missing dtype mapping'

print('All structure checks passed.')
