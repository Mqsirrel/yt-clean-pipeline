---
name: deploy-pwa
description: Release checklist for deploying the YT Clean PWA and Cloudflare Worker (`pwa/`) to production without breaking 24 MiB asset limits, WebKit isolation, or D1 schemas.
---

# Deploy PWA to Cloudflare Workers

Run these steps in order from `pwa/`:

1. **Bump version** (if shipping a release) in `pwa/package.json` (`2.x.y` semver — `analytics.test.ts` asserts `/^2\.\d+\.\d+$/`).
2. **Run full verification gate**:
   ```bash
   cd pwa && npm run check
   ```
3. **Build & verify dist bundle**:
   ```bash
   cd pwa && npm run build && npm run verify:dist
   ```
   Confirm all files in `dist/` are `<= 24 MiB`, `precache-manifest.json` + `sw.js` match, and 0 `webgl`/`roformer` leaks exist.
4. **Check D1 migrations** (if `pwa/migrations/` changed):
   ```bash
   npx wrangler d1 migrations list yt-clean-analytics --remote
   ```
   Apply pending migrations before deploying code that queries new columns.
5. **Deploy** (requires explicit user confirmation):
   ```bash
   npx wrangler deploy
   ```
6. **Post-deploy smoke check**:
   - Confirm `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp` on `/`.
   - Confirm `/analytics` renders and rejects unauthenticated `/api/analytics/summary` requests with `401`.
