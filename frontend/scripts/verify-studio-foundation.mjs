import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

async function source(relativePath) {
  return readFile(path.join(root, relativePath), "utf8");
}

async function verify() {
  const [css, main, app, navigation, shell, themeProvider, landing, environments, algorithms, rewards, customization, customAlgorithm, dashboard, queue, hpo, history, explainability, playground, sandbox, challenge, leaderboard, notFound] = await Promise.all([
    source("src/index.css"),
    source("src/main.tsx"),
    source("src/App.tsx"),
    source("src/config/studio-navigation.ts"),
    source("src/components/studio/StudioShell.tsx"),
    source("src/components/studio/ThemeProvider.tsx"),
    source("src/pages/Landing.tsx"),
    source("src/pages/EnvironmentSelection.tsx"),
    source("src/pages/AlgorithmSelection.tsx"),
    source("src/pages/RewardPolicyEditor.tsx"),
    source("src/pages/EnvironmentCustomization.tsx"),
    source("src/pages/CustomAlgorithmUpload.tsx"),
    source("src/pages/Dashboard.tsx"),
    source("src/pages/ExperimentQueue.tsx"),
    source("src/pages/HyperparameterOptimization.tsx"),
    source("src/pages/PastExperiments.tsx"),
    source("src/pages/ExplainableRL.tsx"),
    source("src/pages/Playground.tsx"),
    source("src/pages/PlaygroundSandbox.tsx"),
    source("src/pages/ChallengeBuilder.tsx"),
    source("src/pages/ChallengeLeaderboard.tsx"),
    source("src/pages/NotFound.tsx"),
  ]);

  assert.match(css, /--studio-sidebar:/, "studio sidebar token is required");
  assert.match(css, /\.studio-page\s*\{/, "shared studio page class is required");
  assert.match(css, /Space Grotesk/, "research heading font is required");
  assert.match(main, /StudioThemeProvider/, "app must mount the theme provider");
  assert.match(themeProvider, /defaultTheme="light"/, "light theme must be the default");
  assert.match(themeProvider, /storageKey="rl-studio-theme"/, "theme must persist");
  assert.match(app, /StudioShell/, "research routes must use the studio shell");
  assert.match(shell, /<Outlet\s*\/>/, "studio shell must render nested routes");

  for (const group of ["Workspace", "Operations", "Resources", "Compute", "Test"]) {
    assert.match(navigation, new RegExp(`label: ["']${group}["']`), `${group} navigation group is required`);
  }

  for (const route of [
    "/overview",
    "/dashboard",
    "/environments",
    "/algorithms",
    "/reward-policy",
    "/experiment-queue",
    "/past-experiments",
    "/playground",
  ]) {
    assert.match(navigation, new RegExp(`["']${route}["']`), `${route} must be navigable`);
  }

  assert.match(landing, /RL research, finally in one place/, "landing must communicate the research-studio value");
  assert.match(landing, /to="\/overview"/, "landing must provide a research-home entry point");
  assert.match(environments, /ResourcePickerShell/, "environment catalog must use the shared resource picker");
  assert.match(environments, /PageHeader/, "environment catalog must use the shared page header");
  assert.match(algorithms, /ResourcePickerShell/, "algorithm catalog must use the shared resource picker");
  assert.match(algorithms, /PageHeader/, "algorithm catalog must use the shared page header");
  assert.match(rewards, /PageHeader/, "reward design must use the shared page header");
  assert.match(customization, /PageHeader/, "environment customization must use the shared page header");
  assert.match(customAlgorithm, /ValidationSummary/, "custom algorithm import must expose persistent validation");
  assert.match(dashboard, /PageHeader/, "training dashboard must use the shared page header");
  assert.match(dashboard, /RunSetup/, "training dashboard must expose the run setup surface");
  assert.match(dashboard, /RunProgress/, "training dashboard must expose run progress");
  assert.match(dashboard, /RunResults/, "training dashboard must expose run results");
  assert.match(dashboard, /TrainingWorkspace/, "training dashboard must use the shared workspace layout");
  assert.match(queue, /PageHeader/, "experiment queue must use the shared page header");
  assert.match(hpo, /PageHeader/, "hyperparameter search must use the shared page header");
  assert.match(history, /PageHeader/, "experiment history must use the shared page header");
  assert.match(explainability, /PageHeader/, "explainability must use the shared page header");
  assert.match(explainability, /Decision trace/, "explainability must identify the decision-trace workspace");
  assert.match(playground, /PageHeader/, "playground must use the shared page header");
  assert.match(sandbox, /PageHeader/, "playground sandbox must use the shared page header");
  assert.match(challenge, /PageHeader/, "challenge builder must use the shared page header");
  assert.match(leaderboard, /PageHeader/, "challenge leaderboard must use the shared page header");
  assert.match(notFound, /EmptyState/, "not-found route must use the shared empty state");
}

verify()
  .then(() => console.log("studio foundation acceptance checks passed"))
  .catch((error) => {
    console.error(error.message);
    process.exitCode = 1;
  });
