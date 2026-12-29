# SET finder in the phone browser

Both models run **on the phone itself** (onnxruntime-web: WebGPU when the browser has it,
otherwise WebAssembly). The PC only serves the files.

## Try it on your phone

1. Once: `pip install cryptography`
2. From the `set_solver` folder:
   ```
   python web/serve.py
   ```
   It prints an address like `https://192.168.1.23:8443`. If Windows asks whether Python may use the
   network, allow **Private networks**.
3. On the phone (same Wi-Fi as the PC), open that address.
4. The phone warns that the connection/certificate isn't trusted. That's expected for this home-made
   certificate:
   * Chrome (Android): **Advanced → Proceed to …**
   * Safari (iPhone): **Show Details → visit this website**
5. Tap **Start camera** and allow camera access.

* The first load downloads the models (about 17 MB) and the ONNX runtime from a CDN, so the phone needs internet.
* Tap a SET in the left panel to outline its cards on the picture; tap it again to hide it.
* Tap the picture to freeze or unfreeze it.
* **Switch camera** toggles front and back.
* The bottom-left line shows which engine runs (`webgpu` or `wasm`) and the time per step.
* Holding the phone sideways gives the biggest picture.

Without the phone, open `https://localhost:8443` on the PC and use **Open photo or video** to test with files.

## After retraining

```
python train/export_web.py --det runs/pose/cards/weights/best.pt --cls runs/classify/cards/weights/best.pt
```

This rewrites `web/models/det.onnx` and `web/models/cls.onnx`. Then reload the page.

## Hosting it publicly

The folder is a static site: upload `index.html`, the three `.js` files and `models/` to any HTTPS
host (Netlify, GitHub Pages, Cloudflare Pages...). Don't upload `serve.py` or the `.cert` folder it
creates: `.cert` holds the private key of your local certificate.

## Options (add to the address)

* `?backend=wasm` forces WebAssembly (if WebGPU misbehaves)
* `?conf=0.5` sets a stricter card-detection threshold (default 0.4)

## Files

| file | what |
|---|---|
| `index.html` | page layout (SET panel on the left, camera view on the right) |
| `app.js` | camera, running the models, drawing |
| `core.js` | letterbox, detector decoding, card warping, SET finding, label smoothing over frames |
| `icons.js` | the card icons |
| `serve.py` | HTTPS server for your local network |
