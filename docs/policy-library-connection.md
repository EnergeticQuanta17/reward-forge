# Policy Library connection

The frontend uses `/backend` on its own origin for API requests, saved videos,
downloads, and WebSockets. Vite forwards these requests to the local backend.
Forwarding the frontend port is sufficient; the browser does not need a separate
connection to port 8000.

For a backend on a different machine or binding, start the frontend with
`RL_STUDIO_BACKEND_URL=http://BACKEND_HOST:8000`. This is a server-side setting;
the browser continues using the frontend origin. `start-lan.sh` sets the upstream
to the backend port it starts. A concrete Vite `--host` binding is used as the
default upstream host; wildcard bindings use loopback.

`VITE_API_URL` and `VITE_WS_URL` remain explicit direct-browser overrides. Remove
these overrides when using port forwarding, so requests use the proxy.

The backend must be restarted after Python changes when launched without reload.
A stale process can serve saved policies while ignoring newly added collection
filters. Restarting does not remove SQLite policies or saved model/video files.

Verified on 2026-10-02: the live backend returned three latest humanoid skills,
the gallery loaded from both Tailscale and loopback frontend origins, and all
three recorded previews played through `/backend/videos`. The WebSocket connected
through `/backend/ws`.
