<p align="center">
  <img src="assets/logo-wordmark.svg" alt="Vu4ka" width="640">
</p>

<p align="center">
  A small, modern graphics language with a Vulkan-style resource model.<br>
  Write shaders and pipelines once, get GLSL&nbsp;450, SPIR-V, a JSON manifest and a C header out.
</p>

<p align="center">
  <code>.vka2</code> for 2D &nbsp;·&nbsp; <code>.vkal</code> for 3D &nbsp;·&nbsp; compiler: <code>vkac</code> &nbsp;·&nbsp; pure Python 3, no dependencies
</p>

---

## Why

Vulkan and OpenGL shaders are written in GLSL: C-style declarations, `layout(...)` noise,
manually matched locations, hand-computed `std140` offsets, and a pipeline described
somewhere else entirely. Vu4ka keeps the Vulkan model (set/binding resources, SPIR-V, explicit
pipeline state) and drops the boilerplate:

- **Types come after names** (`pos: vec3`), locations and bindings are assigned for you.
- **Shaders and the pipeline that uses them live in one file**, and the compiler checks that
  the vertex outputs and fragment inputs actually match.
- **`let` infers types.** `let l = max(dot(n, sun), 0.0);` just works.
- **2D and 3D are separate profiles** so each one has the right defaults and the wrong
  features are rejected early (no `mat4`/depth/culling in `.vka2`).
- **You get the glue code for free**: uniform structs with correct `std140` padding,
  vertex attribute formats and offsets, shader file names.

## A taste

```rust
// sprite.vka2
module sprite;

texture atlas;

vertex sprite_vs(pos: vec2, uv: vec2, tint: vec4) -> (v_uv: vec2, v_tint: vec4) {
    position = to_ndc(pos);          // pixel coordinates in, clip space out
    v_uv = uv;
    v_tint = tint;
}

fragment sprite_fs(v_uv: vec2, v_tint: vec4) -> (color: vec4) {
    let texel = sample(atlas, v_uv);
    if texel.a < 0.01 { discard; }
    color = texel * v_tint;
}

pipeline Sprite {
    vertex: sprite_vs;
    fragment: sprite_fs;
    blend: alpha;
}
```

```rust
// lit_mesh.vkal  (3D)
uniform Model { world: mat4; }
texture albedo;

vertex mesh_vs(pos: vec3, normal: vec3, uv: vec2) -> (v_n: vec3, v_uv: vec2) {
    v_n = mat3(Model.world) * normal;
    v_uv = uv;
    position = view_proj() * Model.world * vec4(pos, 1.0);
}

fragment mesh_fs(v_n: vec3, v_uv: vec2) -> (color: vec4) {
    let light = lambert(v_n, vec3(0.4, 1.0, 0.3));
    color = vec4(sample(albedo, v_uv).rgb * (0.15 + 0.85 * light), 1.0);
}

pipeline Mesh { vertex: mesh_vs; fragment: mesh_fs; depth: true; cull: back; }
```

More in [`examples/`](examples) and the full reference in [`docs/SPEC.md`](docs/SPEC.md).

## 2D vs 3D

| | `.vka2` (2D) | `.vkal` (3D) |
|---|---|---|
| `position` is | `vec2` (clip space, `z=0`) | `vec4` |
| Built-in uniform | `Canvas { size: vec2; time: f32 }` | `Scene { view, proj: mat4; cam_pos: vec3; time: f32 }` |
| Built-in helpers | `to_ndc(px)` | `view_proj()`, `lambert(n, l)` |
| `mat4` | not allowed (use `mat3`) | yes |
| Pipeline `depth` / `cull` | not allowed | yes (default `true` / `back`) |
| Default blend | `alpha` | `none` |

Built-ins (`Canvas`, `Scene`, `PI`, `TAU`, `saturate`, ...) are only added to the output when
your code uses them, so they never cost you a binding you did not ask for.

## Install and use

Needs Python 3.8+ (Termux: `pkg install python`).

```sh
git clone https://github.com/mertcakh2-cmd/Vu4ka && cd Vu4ka
export PATH="$PWD/bin:$PATH"          # or run: python3 compiler/vkac.py ...

vkac new 2d hello                     # creates hello.vka2
vkac new 3d cube                      # creates cube.vkal
vkac check examples/2d/sprite.vka2    # parse + type-check
vkac build examples/3d/lit_mesh.vkal -o build
vkac build examples/3d/lit_mesh.vkal -o build --spv    # + SPIR-V, needs glslang (Termux: pkg install glslang)
```

`vkac build` writes, per module:

| File | What it is |
|---|---|
| `<module>.<stage>.vert` / `.frag` | GLSL 450 (Vulkan flavour), one file per stage |
| `<module>.<stage>.<ext>.spv` | SPIR-V, with `--spv` |
| `<module>.json` | resources (set/binding/std140 layout), vertex layout, pipeline state |
| `<module>.h` | C header: `std140` structs with padding and size asserts, vertex attribute tables, shader names |

Errors point at the source:

```
bad.vka2:3:23: error: unknown type 'float' (try f32, i32, u32, bool, vec2..vec4, ivecN, uvecN, mat2..mat4)
    vertex sprite_vs(pos: float, uv: vec2) -> (v_uv: vec2) {
                          ^
```

### Docker, pip, and Termux

| Where | How |
|---|---|
| **Termux** | Docker does not run on Termux (no daemon on Android). Use the native launcher `bin/vkac`, or `pip install .` (needs only `pkg install python`). For SPIR-V: `pkg install glslang`. |
| **Any terminal with Docker/Podman** (Linux, macOS, Windows/WSL, servers, CI) | `docker run --rm -v "$PWD":/work ghcr.io/<you>/vu4ka build game.vkal -o build --spv` |
| **Same, shorter** | `scripts/vkac-docker build game.vkal -o build --spv` (builds the image the first time, runs as your user) |
| **pip** | `pip install .` then `vkac ...` |

The image (`Dockerfile`) is Alpine + Python + glslang, so `--spv` works with nothing else installed.
Every push to `main` publishes `ghcr.io/<you>/vu4ka` for `linux/amd64` and `linux/arm64` through
`.github/workflows/docker.yml`. After the first publish, set the package to public in your GitHub
profile under Packages so anyone can pull it.

### Using the output from an engine

Every uniform and texture lives in descriptor set 0 at the binding printed in the header.
Vertex data is one interleaved, tightly packed buffer in declaration order.

```c
#include "lit_mesh.h"

vka_lit_mesh_Scene scene = { /* view, proj, cam_pos, time */ };
// upload `scene` to a uniform buffer bound at VKA_LIT_MESH_BINDING_SCENE

VkVertexInputBindingDescription bind = { 0, VKA_LIT_MESH_MESH_STRIDE, VK_VERTEX_INPUT_RATE_VERTEX };
for (int i = 0; i < VKA_LIT_MESH_MESH_ATTR_COUNT; i++) {
    attrs[i] = (VkVertexInputAttributeDescription){
        VKA_LIT_MESH_MESH_ATTRS[i].location, 0,
        VKA_LIT_MESH_MESH_ATTRS[i].format, VKA_LIT_MESH_MESH_ATTRS[i].offset };
}
// load VKA_LIT_MESH_MESH_VERT / VKA_LIT_MESH_MESH_FRAG (.spv) into shader modules
```

OpenGL 4.6 can consume the same SPIR-V through `GL_ARB_gl_spirv`; for WebGPU/Metal/DirectX,
run the SPIR-V through SPIRV-Cross or naga.

## Status

**v0.1** is a shader and pipeline language plus its compiler. It is **not** a replacement
for the Vulkan or OpenGL runtime: you still create devices, swapchains and buffers with the
API (or your engine) and feed it what Vu4ka generates.

What is implemented and tested: lexer, parser, type inference for `let`, 2D/3D profile rules,
vertex/fragment interface checking, dead-code elimination, dependency ordering, GLSL, JSON and
C backends, CLI.

Known limits (see the roadmap): vertex and fragment stages only; no arrays, structs, compute,
`as` casts or ternary expressions; one descriptor set; `let` inference falls back to an explicit
annotation for things like ternaries. The GLSL is checked for structure by the test suite, and
CI validates it with `glslangValidator` on every push.

## Roadmap

- structs and fixed-size arrays, storage buffers, push constants
- compute stages (`.vka2`/`.vkal` `compute` blocks)
- direct SPIR-V emission (no glslang dependency)
- a tiny reference runtime (Vulkan + OpenGL) so a window and a triangle take ten lines
- editor support (TextMate grammar, tree-sitter)

## Contributing

`python3 -m unittest discover -s tests` runs everything. Issues and PRs welcome.

## License

MIT, see [LICENSE](LICENSE).
