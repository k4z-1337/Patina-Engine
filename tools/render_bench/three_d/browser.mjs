// One Chromium process and a fresh visible page per capture. All assets are local.
// The controller transports the Rust JSON as text to avoid JS truncating u64 fields.
import { createRequire } from "node:module";
import { writeFile } from "node:fs/promises";
import { join } from "node:path";
import { createHash } from "node:crypto";

const require = createRequire(import.meta.url);
const { chromium } = require("playwright");
const [side, requestText, site, stem] = process.argv.slice(2);
if (!/^[AB]$/.test(side) || !stem) throw Error("expected A|B REQUEST_JSON SITE STEM");
const request = JSON.parse(requestText);
const fallback = request.backend === "webgl2";
if (!fallback && request.backend !== "webgpu") throw Error("unsupported browser backend");
const software = request.device_class === "software";
const flags = ["--window-size=1450,930", "--disable-background-networking", "--disable-sync"];
if (fallback) flags.push("--disable-features=WebGPU", "--disable-webgpu", "--enable-webgl");
if (software) {
  flags.push("--use-angle=swiftshader", "--enable-unsafe-swiftshader");
  if (!fallback) flags.push("--enable-unsafe-webgpu", "--use-webgpu-adapter=swiftshader",
                            "--use-vulkan=swiftshader", "--enable-features=Vulkan");
}
const browser = await chromium.launch({ headless: false, args: flags });
const detail = { version: browser.version(), flags, side, request, messages: [] };
try {
  const cdp = await browser.newBrowserCDPSession();
  const info = await cdp.send("SystemInfo.getInfo");
  detail.devices = info.gpu.devices;
  detail.glRenderer = info.gpu.auxAttributes?.glRenderer;
  if (software && !/swiftshader/i.test(JSON.stringify([detail.devices, detail.glRenderer]))) {
    throw Error("SwiftShader missing from Chromium GPU service diagnostics");
  }

  const page = await browser.newPage({ viewport: {width: 1370, height: 805}, deviceScaleFactor: 1 });
  const errors = [];
  page.on("pageerror", e => errors.push(String(e)));
  page.on("console", msg => {
    detail.messages.push([msg.type(), msg.text().slice(0, 1800)]);
    if (msg.type() === "error" || /validation error|invalid (?:bind|command|pipeline)|context lost|GPUDevice was lost/i.test(msg.text())) {
      errors.push(msg.text().slice(0, 1800));
    }
  });
  const name = "bench_" + side.toLowerCase();
  const origin = "http://127.0.0.1:8123/";
  const assets = new Map([[origin + name + ".js", "text/javascript"], [origin + name + "_bg.wasm", "application/wasm"]]);
  const headers = {"Cross-Origin-Opener-Policy": "same-origin", "Cross-Origin-Embedder-Policy": "require-corp"};
  // Intercept the entire page, including the virtual loopback origin. No listener.
  await page.route("**/*", route => {
    const url = route.request().url();
    if (url === origin) return route.fulfill({headers, contentType: "text/html",
      body: '<!doctype html><meta charset="UTF-8"><title>Patina 3D</title><style>body{margin:0;background:#333}canvas{display:block}</style><canvas id="proof"></canvas>'});
    if (assets.has(url)) return route.fulfill({headers, contentType:assets.get(url), path: join(site, url.slice(origin.length))});
    return route.abort();
  });
  await page.goto(origin);
  await page.bringToFront();
  const result = await page.evaluate(async ({name, requestText, fallback}) => {
    if (!isSecureContext || !crossOriginIsolated || document.hidden) throw Error("invalid or hidden local test page");
    let hidden = false;
    document.addEventListener("visibilitychange", () => {if (document.hidden) hidden = true;});
    const canvas = document.getElementById("proof");
    const mod = await import("./" + name + ".js");
    const exports = await mod.default();
    let delta = Infinity;
    let last = performance.now();
    for (let i = 0; i < 10000; i++) {
      const now = performance.now();
      if (now > last) delta = Math.min(delta, now - last);
      last = now;
    }
    const meta = { clock_step_ns: Number.isFinite(delta) ? Math.round(delta * 1e6) : null };
    if (!fallback) {
      const adapter = await navigator.gpu?.requestAdapter();
      if (!adapter) throw Error("WebGPU preflight returned no adapter");
      const gpu = adapter.info;
      meta.probe = {vendor:gpu.vendor, architecture:gpu.architecture, description:gpu.description,
                    device:gpu.device, fallback:gpu.isFallbackAdapter, timestamps:adapter.features.has("timestamp-query")};
    }
    const data = await mod.measure(requestText);
    if (hidden || document.hidden) throw Error("hidden page during run");
    const actual = JSON.parse(data.report);
    if (canvas.width !== actual.width || canvas.height !== actual.height || devicePixelRatio !== 1) throw Error("canvas extent mismatch");
    if (fallback) {
      const gl = canvas.getContext("webgl2");
      if (!(gl instanceof WebGL2RenderingContext) || gl.isContextLost()) throw Error("no live WebGL2 context");
      const info = gl.getExtension("WEBGL_debug_renderer_info");
      meta.probe = {version: gl.getParameter(gl.VERSION), renderer:info && gl.getParameter(info.UNMASKED_RENDERER_WEBGL)};
    } else if (!(canvas.getContext("webgpu") instanceof GPUCanvasContext)) {
      throw Error("no WebGPU canvas context");
    }
    meta.wasm_bytes_after_export = String(BigInt(exports.memory.buffer.byteLength));
    function encode(bytes) {
      if (!(bytes instanceof Uint8Array)) throw Error("expected Uint8Array");
      let parts = [];
      for (let i = 0; i < bytes.length; i += 16384) parts.push(String.fromCharCode(...bytes.subarray(i, i + 16384)));
      return btoa(parts.join(""));
    }
    return {report:data.report, rgba:encode(data.rgba), png:encode(data.png), meta};
  }, {name, requestText, fallback});
  detail.browser = result.meta;
  const record = JSON.parse(result.report);
  const actual = record.capabilities.capabilities.backend;
  if (record.side !== side || record.backend !== request.backend || actual !== (fallback ? "Gl" : "BrowserWebGpu")) {
    throw Error("backend/client mismatch: " + actual);
  }
  const identity = [record.adapter, JSON.stringify(result.meta.probe)].join(" ");
  if (software && !/swiftshader|swift shader/i.test(identity) && result.meta.probe.fallback !== true) {
    throw Error("no adapter confirmation for SwiftShader: " + identity);
  }
  if (!software && (/swiftshader|software rasterizer|llvmpipe/i.test(identity) || result.meta.probe.fallback === true)) {
    throw Error("software fallback is not a physical measurement");
  }
  const screen = await page.locator("#proof").screenshot();
  if (errors.length) throw Error(errors.slice(0, 4).join("\n"));
  const pixels = Buffer.from(result.rgba, "base64");
  if (pixels.length !== record.width * record.height * 4 ||
      record.rgba_sha256 !== createHash("sha256").update(pixels).digest("hex")) throw Error("unexpected capture data");
  const save = (ext, data) => writeFile(stem + "." + ext, data, {flag:"wx"});
  await save("canvas.png", screen);
  await save("rgba", pixels);
  await save("png", Buffer.from(result.png, "base64"));
  await save("json", result.report);
  detail.rgba_sha256 = record.rgba_sha256;
} finally {
  console.log(JSON.stringify(detail));
  await browser.close();
}
