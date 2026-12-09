"""Embed physics.wasm into index.html as base64 so the page runs the C++ core from file://.

Usage:  python embed_wasm.py [physics.wasm] [index.html]
Re-running replaces the previous embedded binary. An empty tag = JS fallback.
"""
import base64, pathlib, re, sys

wasm = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else 'physics.wasm')
html = pathlib.Path(sys.argv[2] if len(sys.argv) > 2 else 'index.html')
data = wasm.read_bytes()
if data[:4] != b'\0asm':
    sys.exit(f'{wasm} is not a WebAssembly binary')
b64 = base64.b64encode(data).decode('ascii')
text = html.read_text(encoding='utf-8')
pattern = re.compile(r'(<script id="physics-wasm" type="application/octet-stream">)(.*?)(</script>)', re.S)
if not pattern.search(text):
    sys.exit('physics-wasm <script> tag not found in ' + str(html))
text = pattern.sub(lambda m: m.group(1) + b64 + m.group(3), text, count=1)
html.write_text(text, encoding='utf-8', newline='')
print(f'embedded {len(data):,} bytes of WASM ({len(b64):,} base64 chars) into {html}')
