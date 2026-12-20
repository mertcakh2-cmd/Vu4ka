# Vu4ka language reference (v0.1)

Files end in `.vka2` (2D profile) or `.vkal` (3D profile). The extension selects the profile;
`vkac --profile 2d|3d` overrides it.

## 1. Lexical

- Comments: `// line` and `/* block */`.
- Identifiers: `[A-Za-z_][A-Za-z0-9_]*`. Names starting with `gl_` and GLSL reserved words
  (`input`, `output`, `filter`, `buffer`, `sample`, `main`, ...) cannot be declared.
- Numbers: `1`, `1.0`, `.5`, `1e-3`, `7u` (unsigned). A number with `.` or an exponent is `f32`,
  with a `u` suffix `u32`, otherwise `i32`.
- Keywords: `module const uniform texture fn vertex fragment pipeline let var if else for in while loop return break continue discard`.

## 2. Types

| Vu4ka | GLSL |
|---|---|
| `f32` `i32` `u32` `bool` | `float` `int` `uint` `bool` |
| `vec2` `vec3` `vec4` | same |
| `ivec2..4`, `uvec2..4` | same |
| `mat2` `mat3` `mat4` | same (`mat4` is 3D only) |

`bool` cannot cross a stage boundary (vertex output / fragment input).
Integer varyings are emitted `flat` automatically.

## 3. Declarations

```rust
module name;                         // optional, names the output files

const PI2: f32 = 6.2831853;          // compile-time constant

uniform Block { a: vec4; b: f32; }   // std140 uniform buffer, set 0, next free binding
texture albedo;                      // sampler2D, set 0, next free binding

fn helper(x: f32, y: vec3) -> vec3 { return y * x; }   // `-> T` is optional

vertex   vs(pos: vec3, uv: vec2) -> (v_uv: vec2) { ... }
fragment fs(v_uv: vec2)          -> (color: vec4) { ... }

pipeline Name {
    vertex: vs;
    fragment: fs;
    depth: true;        // 3D only
    cull: back;         // 3D only: none | back | front
    blend: alpha;       // none | alpha | additive
    topology: triangles;// triangles | strip | lines | points
}
```

Declaration order does not matter; the compiler emits helpers in dependency order and drops
anything a stage does not reach. Recursion is an error (GLSL forbids it).

### Bindings

Uniform blocks and textures are numbered in declaration order, starting at 0 in descriptor
set 0. Built-ins that you use (see section 6) are declared first, so `Canvas` / `Scene` is
binding 0 whenever it is used. The binding table is in `<module>.json` and as `#define`s in
`<module>.h`. A binding is only emitted in a stage that uses it, but the numbers are global,
so one pipeline layout fits every stage.

### Stage interface

- Vertex parameters are vertex inputs, locations `0, 1, 2...` in order.
- Vertex outputs and fragment parameters are matched **by position and type**, not by name.
- Fragment outputs are colour attachments, locations `0, 1, ...` in order.
- Vertex layout: one interleaved buffer, tightly packed, in parameter order
  (`f32`=4 bytes, `vecN`=4N bytes). Formats are `R32...` `SFLOAT`/`SINT`/`UINT`.

## 4. Statements

```rust
let a = expr;            // immutable (emitted `const`), type inferred
let a: vec3 = expr;      // explicit type
var s: f32 = 0.0;        // mutable
var t: f32;              // mutable, uninitialised

if cond { ... } else if cond { ... } else { ... }     // no parentheses needed
while cond { ... }
loop { ... break; }                                    // infinite loop
for i in 0..n { ... }                                  // i = 0 .. n-1  (i32)
for i in 0..=n { ... }                                 // inclusive

return expr;   // functions only
discard;       // fragment only
```

Expressions are GLSL expressions: arithmetic, comparisons, `&&` `||` `!`, swizzles
(`v.xyz`, `c.rgb`), indexing (`m[0]`), constructors (`vec3(x)`, `f32(i)`), and all GLSL built-in
functions. Not supported yet: `?:`, `as`, arrays, structs.

### Type inference

`let` infers from literals, constructors, user functions, variables, uniform fields, swizzles,
indexing, the usual arithmetic promotion rules, and GLSL built-ins (`dot`, `length`, `max`,
`mix`, `normalize`, ...). When it cannot decide it says so and asks for an annotation.

## 5. Built-in variables

| Vu4ka | GLSL | Stage |
|---|---|---|
| `position` | `gl_Position` (2D: `vec4(<vec2>, 0, 1)`) | vertex, write |
| `vertex_index` | `gl_VertexIndex` | vertex |
| `instance_index` | `gl_InstanceIndex` | vertex |
| `frag_coord` | `gl_FragCoord` | fragment |
| `front_facing` | `gl_FrontFacing` | fragment |
| `sample(tex, uv)` | `texture(tex, uv)` | any |

## 6. Built-in prelude

Added to the output only when referenced.

Both profiles: `PI`, `TAU`, `saturate(x: f32) -> f32`.

2D: `uniform Canvas { size: vec2; time: f32; }` (size in pixels), `to_ndc(p: vec2) -> vec2`
(pixel position, origin top-left, to clip space).

3D: `uniform Scene { view: mat4; proj: mat4; cam_pos: vec3; time: f32; }`,
`view_proj() -> mat4`, `lambert(n: vec3, l: vec3) -> f32`.

Declare your own item with the same name and the built-in is skipped.

## 7. std140 layout

`vkac` computes std140 offsets for every uniform block. Scalars align to 4, `vec2` to 8,
`vec3`/`vec4` to 16, matrices are arrays of 16-byte-aligned columns, and the block size
rounds up to 16. The generated C header mirrors this exactly, with explicit padding and a
`_Static_assert` on the size.

## 8. Output manifest (`<module>.json`)

```json
{
  "vu4ka": "0.1.0", "module": "lit_mesh", "profile": "3d",
  "resources": [{ "name": "Scene", "kind": "uniform_buffer", "set": 0, "binding": 0,
                  "size": 144, "fields": [{ "name": "view", "type": "mat4", "offset": 0, "size": 64 }] }],
  "pipelines": [{ "name": "Mesh", "shaders": { "vertex": "...", "fragment": "..." },
                  "vertex_stride": 32, "vertex_attributes": [ ... ],
                  "bindings": [{ "binding": 0, "stages": ["vertex", "fragment"] }],
                  "depth_test": true, "cull_mode": "back", "blend": "none", "topology": "triangles" }]
}
```

## 9. Errors

Errors are reported as `file:line:col: error: message` with the source line and a caret.
`vkac` exits with status 1 on any error.
