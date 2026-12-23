import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react-swc";
import path from "path";
import fs from "fs";
import type { Plugin } from "vite";
import { componentTagger } from "lovable-tagger";

// The static showcase build only routes the landing page and /showcase, so the large
// public/ folders used by the full studio (≈40 MB of environment previews) are dropped.
function pruneBuild(name: string, dirs: string[]): Plugin {
  let outDir = "dist";
  return {
    name,
    apply: "build",
    configResolved(config) {
      outDir = path.resolve(config.root, config.build.outDir);
    },
    closeBundle() {
      for (const dir of dirs) {
        fs.rmSync(path.join(outDir, dir), { recursive: true, force: true });
      }
    },
  };
}

const UNLISTED_SHOWCASES = ["showcase/halfcheetah-backflips", "showcase/halfcheetah-front-leg-lift", "showcase/hopper-hop-backwards",
  // Real runs, not listed: superseded budgets, and a peg result that a 10-seed re-test did not confirm.
  "showcase/aloha-peg", "showcase/go1-footstand-eureka", "showcase/go1-handstand-eureka"];

// https://vitejs.dev/config/
export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), "");
  const hostIndex = process.argv.indexOf("--host");
  const bindHost = hostIndex >= 0 ? process.argv[hostIndex + 1] : undefined;
  // A concrete LAN binding normally shares the backend host. Wildcard binds use loopback.
  const backendHost = bindHost && !["0.0.0.0", "::"].includes(bindHost) && !bindHost.startsWith("-") ? bindHost : "127.0.0.1";
  const backendTarget = env.RL_STUDIO_BACKEND_URL || `http://${backendHost}:${env.BACKEND_PORT || "8000"}`;
  // Subpath hosting (e.g. https://me.dev/rl-studio/): set VITE_BASE_PATH=/rl-studio/ at build time.
  const rawBase = env.VITE_BASE_PATH || process.env.VITE_BASE_PATH || "/";
  const base = `/${rawBase.replace(/^\/+|\/+$/g, "")}/`.replace(/^\/\/$/, "/");
  return {
    base,
    server: {
      host: "::",
      port: Number(process.env.VITE_PORT ?? 8080),
      allowedHosts: process.env.VITE_ALLOWED_HOSTS
        ? process.env.VITE_ALLOWED_HOSTS.split(',')
        : [],
      watch: {
        usePolling: true,
        interval: 300,
      },
      proxy: {
        "/backend": {
          target: backendTarget,
          ws: true,
          changeOrigin: true,
          rewrite: requestPath => requestPath.replace(/^\/backend(?=\/|$)/, ""),
        },
      },
    },
    plugins: [
      react(),
      mode === 'development' &&
      componentTagger(),
      (env.VITE_SHOWCASE_ONLY === "1" || process.env.VITE_SHOWCASE_ONLY === "1") &&
        pruneBuild("prune-showcase-build", ["environment-previews", "loop-assets"]),
      // Showcase bundles whose forge_ids are not in forge.db never ship (Results Integrity Rule).
      pruneBuild("prune-unlisted-showcases", UNLISTED_SHOWCASES),
    ].filter(Boolean),
    resolve: {
      alias: {
        "@": path.resolve(__dirname, "./src"),
      },
      dedupe: ['react', 'react-dom'],
    },
  };
});
