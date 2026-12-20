import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "compiler"))

import vkac  # noqa: E402
from vkac import Compiler, VkaError  # noqa: E402


def build(src, name="t.vka2"):
    return Compiler(src, name).build_files()


MIN_2D = """
module t;
vertex vs(pos: vec2) -> (v: vec2) { position = to_ndc(pos); v = pos; }
fragment fs(v: vec2) -> (color: vec4) { color = vec4(v, 0.0, 1.0); }
pipeline P { vertex: vs; fragment: fs; }
"""


class Examples(unittest.TestCase):
    def test_all_examples_compile(self):
        files = glob.glob(os.path.join(ROOT, "examples", "*", "*.vka2")) + \
            glob.glob(os.path.join(ROOT, "examples", "*", "*.vkal"))
        self.assertGreaterEqual(len(files), 4)
        for f in files:
            with self.subTest(f=os.path.basename(f)):
                with open(f, encoding="utf-8") as fh:
                    out = Compiler(fh.read(), f).build_files()
                self.assertTrue(any(k.endswith(".vert") for k in out))
                self.assertTrue(any(k.endswith(".frag") for k in out))
                json.loads(next(v for k, v in out.items() if k.endswith(".json")))


class Profiles(unittest.TestCase):
    def test_extension_picks_profile(self):
        self.assertEqual(Compiler(MIN_2D, "a.vka2").profile, "2d")
        src3 = MIN_2D.replace("position = to_ndc(pos)", "position = vec4(pos, 0.0, 1.0)")
        self.assertEqual(Compiler(src3, "a.vkal").profile, "3d")
        with self.assertRaises(VkaError):
            Compiler(MIN_2D, "a.txt")

    def test_2d_position_is_vec2(self):
        out = build(MIN_2D)
        self.assertIn("gl_Position = vec4(to_ndc(pos), 0.0, 1.0);", out["t.vs.vert"])

    def test_3d_position_is_vec4(self):
        src = MIN_2D.replace("position = to_ndc(pos)", "position = vec4(pos, 0.0, 1.0)")
        out = build(src, "t.vkal")
        self.assertIn("gl_Position = vec4(pos, 0.0, 1.0);", out["t.vs.vert"])

    def test_2d_rejects_mat4_depth_cull(self):
        with self.assertRaises(VkaError):
            Compiler("uniform U { m: mat4; }", "a.vka2")
        for key in ("depth: true", "cull: back"):
            src = MIN_2D.replace("fragment: fs;", f"fragment: fs; {key};")
            with self.assertRaises(VkaError, msg=key):
                Compiler(src, "a.vka2")

    def test_prelude_only_when_used(self):
        src = """module t;
        vertex vs(pos: vec2) -> (v: vec2) { position = pos; v = pos; }
        fragment fs(v: vec2) -> (color: vec4) { color = vec4(v, 0.0, 1.0); }
        pipeline P { vertex: vs; fragment: fs; }"""
        c = Compiler(src, "a.vka2")
        self.assertEqual(c.bindings, [])
        c2 = Compiler(MIN_2D, "a.vka2")
        self.assertEqual([b["name"] for b in c2.bindings], ["Canvas"])


class Language(unittest.TestCase):
    def test_let_inference(self):
        src = """module t;
        fn f(a: vec3) -> f32 { return dot(a, a); }
        vertex vs(pos: vec2) -> (v: vec2) { position = pos; v = pos; }
        fragment fs(v: vec2) -> (color: vec4) {
            let a = 1.0;
            let b = vec3(v, a);
            let c = b * 2.0 + vec3(1.0);
            let d = f(c);
            let e = c.xy;
            let g = sample_me(d);
            color = vec4(c, d + e.x + g);
        }
        fn sample_me(x: f32) -> f32 { return x; }
        pipeline P { vertex: vs; fragment: fs; }"""
        out = build(src, "a.vka2")["t.fs.frag"]
        for line in ("const float a = 1.0;", "const vec3 b = vec3(v, a);", "const vec3 c =",
                     "const float d = f(c);", "const vec2 e = c.xy;", "const float g = sample_me(d);"):
            self.assertIn(line, out)

    def test_cannot_infer_message(self):
        src = MIN_2D.replace("color = vec4(v, 0.0, 1.0);", "let q = v.x > 0.5 ? 1.0 : 0.0; color = vec4(q);")
        with self.assertRaises(VkaError) as cm:
            build(src)
        self.assertIn("cannot infer", cm.exception.msg)

    def test_control_flow(self):
        src = MIN_2D.replace("color = vec4(v, 0.0, 1.0);", """
            var acc: f32 = 0.0;
            for i in 0..4 { acc += f32(i); }
            for j in 0..=2 { acc += 1.0; }
            if acc > 3.0 { acc = 1.0; } else if acc > 1.0 { acc = 2.0; } else { acc = 0.0; }
            while acc < 10.0 { acc += 1.0; }
            loop { break; }
            color = vec4(acc);""")
        out = build(src)["t.fs.frag"]
        self.assertIn("for (int i = 0; i < 4; i++) {", out)
        self.assertIn("for (int j = 0; j <= 2; j++) {", out)
        self.assertIn("if (acc > 3.0) {", out)
        self.assertIn("else if (acc > 1.0) {", out)
        self.assertIn("else {", out)
        self.assertIn("while (acc < 10.0) {", out)
        self.assertIn("while (true) {", out)

    def test_dead_code_is_dropped(self):
        src = MIN_2D.replace("pipeline", "fn unused() -> f32 { return 1.0; }\nconst UNUSED: f32 = 2.0;\npipeline")
        out = build(src)
        self.assertNotIn("unused", out["t.fs.frag"])
        self.assertNotIn("UNUSED", out["t.vs.vert"])

    def test_fn_ordering_is_dependency_based(self):
        src = """module t;
        fn a() -> f32 { return b() + 1.0; }
        fn b() -> f32 { return 2.0; }
        vertex vs(pos: vec2) -> (v: vec2) { position = pos; v = pos; }
        fragment fs(v: vec2) -> (color: vec4) { color = vec4(a()); }
        pipeline P { vertex: vs; fragment: fs; }"""
        out = build(src, "a.vka2")["t.fs.frag"]
        self.assertLess(out.index("float b()"), out.index("float a()"))

    def test_recursion_rejected(self):
        src = "fn a() -> f32 { return a(); }"
        with self.assertRaises(VkaError):
            Compiler(src, "a.vka2")

    def test_integer_varyings_are_flat(self):
        src = """module t;
        vertex vs(pos: vec2, id: u32) -> (v_id: u32) { position = pos; v_id = id; }
        fragment fs(v_id: u32) -> (color: vec4) { color = vec4(f32(v_id)); }
        pipeline P { vertex: vs; fragment: fs; }"""
        out = build(src, "a.vka2")
        self.assertIn("flat out uint v_id;", out["t.vs.vert"])
        self.assertIn("flat in uint v_id;", out["t.fs.frag"])


class Errors(unittest.TestCase):
    def fails(self, src, needle, name="a.vka2"):
        with self.assertRaises(VkaError) as cm:
            build(src, name)
        self.assertIn(needle, cm.exception.msg)
        return cm.exception

    def test_unknown_type(self):
        e = self.fails("fn f(a: float) -> f32 { return 1.0; }", "unknown type")
        self.assertEqual(e.line, 1)

    def test_varying_mismatch(self):
        self.fails(MIN_2D.replace("fs(v: vec2)", "fs(v: vec3)"), "varying #0")

    def test_missing_stage(self):
        self.fails(MIN_2D.replace("fragment: fs", "fragment: nope"), "no fragment stage named")

    def test_wrong_stage_kind(self):
        self.fails(MIN_2D.replace("vertex: vs", "vertex: fs"), "is a fragment stage")

    def test_bad_enum(self):
        self.fails(MIN_2D.replace("fragment: fs;", "fragment: fs; blend: purple;"), "blend must be")

    def test_reserved_names(self):
        self.fails("const filter: f32 = 1.0;", "reserved")
        self.fails("const position: f32 = 1.0;", "built-in")

    def test_missing_semicolon(self):
        self.fails(MIN_2D.replace("v = pos; }", "v = pos }"), "missing ';'")

    def test_as_cast_hint(self):
        self.fails(MIN_2D.replace("v = pos;", "v = pos as vec2;"), "constructor")

    def test_error_has_position(self):
        src = "module t;\n\nconst X: nope = 1.0;\n"
        e = self.fails(src, "unknown type")
        self.assertEqual((e.line, e.col), (3, 10))


class Layouts(unittest.TestCase):
    def test_std140(self):
        src = """module t;
        uniform U { a: f32; b: vec3; c: f32; d: vec2; e: mat3; f: vec4; }
        vertex vs(pos: vec2) -> (v: vec2) { position = pos; v = pos + U.d; }
        fragment fs(v: vec2) -> (color: vec4) { color = U.f + vec4(U.e[0], U.a + U.b.x + U.c); }
        pipeline P { vertex: vs; fragment: fs; }"""
        c = Compiler(src, "a.vka2")
        fields = {f["name"]: f["offset"] for f in c.layouts["U"]["fields"]}
        self.assertEqual(fields, {"a": 0, "b": 16, "c": 28, "d": 32, "e": 48, "f": 96})
        self.assertEqual(c.layouts["U"]["size"], 112)

    @unittest.skipUnless(shutil.which("cc"), "no C compiler")
    def test_generated_header_compiles_and_sizes_match(self):
        for f in glob.glob(os.path.join(ROOT, "examples", "*", "*.vk*")):
            with open(f, encoding="utf-8") as fh:
                out = Compiler(fh.read(), f).build_files()
            with tempfile.TemporaryDirectory() as d:
                name = next(k for k in out if k.endswith(".h"))
                with open(os.path.join(d, name), "w") as fh:
                    fh.write(out[name])
                with open(os.path.join(d, "t.c"), "w") as fh:
                    fh.write(f'#include "{name}"\nint main(void){{return 0;}}\n')
                r = subprocess.run(["cc", "-std=c11", "-Wall", "-Werror", "-Wno-unused-const-variable",
                                    "-c", os.path.join(d, "t.c"), "-o", os.path.join(d, "t.o")],
                                   capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stderr)

    def test_vertex_layout(self):
        c = Compiler(MIN_2D, "a.vka2")
        m = c.manifest()["pipelines"][0]
        self.assertEqual(m["vertex_stride"], 8)
        self.assertEqual(m["vertex_attributes"][0]["format"], "VK_FORMAT_R32G32_SFLOAT")


class Cli(unittest.TestCase):
    def run_cli(self, *args, cwd=None):
        return subprocess.run([sys.executable, os.path.join(ROOT, "compiler", "vkac.py"), *args],
                              capture_output=True, text=True, cwd=cwd)

    def test_new_check_build(self):
        with tempfile.TemporaryDirectory() as d:
            for kind, ext in (("2d", ".vka2"), ("3d", ".vkal")):
                r = self.run_cli("new", kind, "hello", cwd=d)
                self.assertEqual(r.returncode, 0, r.stderr)
                path = os.path.join(d, "hello" + ext)
                self.assertTrue(os.path.exists(path))
                r = self.run_cli("check", path)
                self.assertEqual(r.returncode, 0, r.stderr)
                r = self.run_cli("build", path, "-o", os.path.join(d, "out"))
                self.assertEqual(r.returncode, 0, r.stderr)
            self.assertTrue(os.path.exists(os.path.join(d, "out", "hello.json")))

    def test_error_output_points_at_source(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "bad.vka2")
            with open(p, "w") as fh:
                fh.write("module bad;\nconst X: nope = 1.0;\n")
            r = self.run_cli("check", p)
            self.assertEqual(r.returncode, 1)
            self.assertIn("bad.vka2:2:", r.stderr)
            self.assertIn("^", r.stderr)


if __name__ == "__main__":
    unittest.main()
