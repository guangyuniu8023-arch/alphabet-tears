# alphabet-tears (眼睛流出字母)

In-app Agent skill: 3-cut portrait video with glowing letters streaming from both eyes and 60Hz collision stacking physics (眼睛流出字母, 30fps 11.7s MP4)

- **Effect ID**: `b5-v19`
- **Output**: MP4 720×960 · 11.7s
- **In-App Compliant**: 100% offline deterministic rendering (Python stdlib + Pillow + NumPy + ffmpeg), bundled OFL fonts, zero external APIs or runtime downloads, validated with `creation-skill-creator` 7-gate strict preflight (`0 errors, 0 warnings`).

## Quick Usage

See [SKILL.md](SKILL.md) for the full in-app execution contract and [references/params.md](references/params.md) for all JSON parameters.

```bash
python3 scripts/render.py --out outputs --config-json '{"source": "input.jpg"}'
```

## License

MIT (see [LICENSE](LICENSE); bundled fonts licensed under SIL OFL 1.1 in `assets/fonts/OFL.txt`).
