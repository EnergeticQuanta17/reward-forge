# Hosting RL Studio publicly

Architecture: static frontend on Cloudflare Pages, FastAPI backend on the GPU machine behind a Cloudflare Tunnel.
Visitors get read-only access. Only the owner (holding an admin token) can start runs. When the backend is
unreachable the site shows a "Live GPU box offline" banner and falls back to recorded runs and the Results table,
which are static files.

```
visitor -> https://studio.example.com  (Cloudflare Pages, static)
              |  fetch / WebSocket
              v
          https://api.example.com      (Cloudflare Tunnel -> localhost:8000, GPU box)
```

## 1. Backend (GPU box)

Environment (e.g. in a systemd unit or `.env`):

| Variable | Meaning |
|---|---|
| `RLS_PUBLIC_READONLY=1` | Every POST/PUT/PATCH/DELETE needs `Authorization: Bearer $RLS_ADMIN_TOKEN`; WebSocket messages that start or change anything need the token (`?token=` on connect or a first `{"type":"auth","data":{"token":...}}` message). Read-only WebSocket streaming stays open. |
| `RLS_ADMIN_TOKEN=<long random string>` | The owner token. If unset while read-only is on, nobody can mutate. Generate with `openssl rand -hex 32`. |
| `RLS_CORS_ORIGINS=https://studio.example.com,https://<project>.pages.dev` | Extra allowed CORS origins (comma list). Must be https origins of the Pages site. |
| `RLS_LLM_RATE_LIMIT=10`, `RLS_LLM_RATE_WINDOW=3600` | In-memory limit per client IP on LLM-calling endpoints (`/api/forge/draft`, `/api/forge/{id}/start`). Resets on restart. |

Run: `cd backend && RLS_PUBLIC_READONLY=1 RLS_ADMIN_TOKEN=... RLS_CORS_ORIGINS=... python main.py` (port 8000).

Note: the MCP agent bridge (`/api/agent/*`, POST) is also gated, so a local agent must send the same bearer token
(or talk to `localhost:8000` from a process started without the flag).

Static mounts `/videos`, `/evaluations`, `/metrics` are public by design (recorded rollouts). Do not put anything private there.

## 2. Cloudflare Tunnel

```bash
cloudflared tunnel login
cloudflared tunnel create rl-studio
cloudflared tunnel route dns rl-studio api.example.com
```

`~/.cloudflared/config.yml`:

```yaml
tunnel: rl-studio
credentials-file: /home/<user>/.cloudflared/<TUNNEL_ID>.json
ingress:
  - hostname: api.example.com
    service: http://localhost:8000
  - service: http_status:404
```

Run it as a service: `sudo cloudflared service install` then `systemctl enable --now cloudflared`.
WebSockets work through tunnels without extra settings. Optionally add Cloudflare rate-limiting / WAF rules on
`api.example.com/api/forge/*` as a second layer.

## 3. Frontend (Cloudflare Pages)

Create a Pages project from the repo with:

- Root directory: `frontend`
- Build command: `npm ci && npm run build`
- Build output directory: `dist`
- Environment variables:
  - `VITE_PUBLIC_MODE=1` (read-only UI; hides operator pages and mutating controls)
  - `VITE_API_URL=https://api.example.com`
  - `VITE_WS_URL=wss://api.example.com/ws`
  - `VITE_REPO_URL=<your public GitHub URL>` (optional)

The build ships a SPA fallback (`public/_redirects`: `/* /index.html 200`). The three unlisted showcase bundles and the
300 MB `environment-previews` are not required; `npm run build` already strips the unlisted showcases. For a purely
static site with no backend at all use `npm run build:showcase` instead (Home, Showcase, Results, How it works only).

## 4. How the owner token works

- The backend compares the bearer token in constant time against `RLS_ADMIN_TOKEN`.
- In the site, click the key icon in the Live Studio top bar and paste the token. It is stored in this browser's
  `localStorage` only (key `rls_admin_token`), attached to API requests as `Authorization: Bearer ...`, and sent over the
  WebSocket as an `auth` message. The page reloads and the operator controls appear.
- "Sign out" clears it. Visitors never see the controls, and even if they edit the UI the backend returns 403.
- Rotate the token by changing `RLS_ADMIN_TOKEN` and restarting the backend.

## 5. Keeping the Results table honest

`python backend/scripts/export_results.py` regenerates `frontend/src/lib/results-data.json` from `backend/database/forge.db`
(completed real forges only, losses included, test fixtures excluded, each row with its `forge_id`). Re-run it and rebuild
after new forges complete.

## Manual Cloudflare steps (owner)

1. Add the domain to Cloudflare (or use `*.pages.dev` and `*.trycloudflare.com` for a trial).
2. `cloudflared tunnel login/create/route dns`, install the service on the GPU box.
3. Create the Pages project, set the environment variables above, deploy.
4. Set `RLS_*` variables on the backend and restart it; test with `curl -X POST https://api.example.com/api/forge/draft` (expect 403).
