import { createRoot } from "react-dom/client";
import "@fontsource-variable/inter/index.css";
import "./styles.css";
import Landing from "./Landing";

const workspace = location.pathname.replace(/\/$/, "") === "/workspace";
document.title = workspace ? "Analysis workspace · TabPrism" : "TabPrism";

function Navigation() {
  return (
    <header>
      <nav className="container" aria-label="Main">
        <a className="brand" href="/">
          <img src="/prism.svg" width="32" height="32" alt="" />
          TabPrism
        </a>
        <a href="/" aria-current={!workspace ? "page" : undefined}>Overview</a>
        <a href="/#how">How it works</a>
        <a href="/#benchmarks">Benchmarks</a>
        <a className="repo" href="https://github.com/himanshu22ye/TabPrism">GitHub ↗</a>
        <a className="button" href="/workspace" aria-current={workspace ? "page" : undefined}>Workspace →</a>
      </nav>
    </header>
  );
}

createRoot(document.getElementById("root")!).render(
  <>
    <Navigation />
    {workspace ? (
      <main className="container">
        <h1>Analysis workspace</h1>
        <p>CSV upload is coming soon. You can already try a recommendation in the API docs with the local backend running.</p>
        <a className="button" href="/docs">Open API docs →</a>
      </main>
    ) : <Landing />}
  </>
);
