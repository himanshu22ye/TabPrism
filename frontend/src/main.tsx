import { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import "@fontsource-variable/inter/index.css";
import "./styles.css";
import Landing from "./Landing";
import Workspace from "./Workspace";

const workspace = location.pathname.replace(/\/$/, "") === "/workspace";
document.title = workspace ? "Analysis workspace · TabPrism" : "TabPrism";

function Navigation() {
  const header = useRef<HTMLElement>(null);
  const [current, setCurrent] = useState("overview");

  useEffect(() => {
    const bar = header.current!;
    const how = document.getElementById("how");
    const benchmarks = document.getElementById("benchmarks");
    function updateSection() {
      if (!how || !benchmarks) return;
      const top = bar.offsetHeight + 16;
      const atEnd = window.scrollY > 0 && window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 1;
      if (benchmarks.getBoundingClientRect().top <= top || atEnd) setCurrent("benchmarks");
      else if (how.getBoundingClientRect().top <= top) setCurrent("how");
      else setCurrent("overview");
    }
    const observer = new ResizeObserver(() => {
      document.documentElement.style.scrollPaddingTop = bar.offsetHeight + "px";
      updateSection();
    });
    observer.observe(bar);
    window.addEventListener("scroll", updateSection, { passive: true });
    window.addEventListener("resize", updateSection);
    return () => {
      observer.disconnect();
      window.removeEventListener("scroll", updateSection);
      window.removeEventListener("resize", updateSection);
    };
  }, []);

  return (
    <header ref={header}>
      <nav className="container" aria-label="Main">
        <a className="brand" href="/">
          <img src="/prism.svg" width="32" height="32" alt="" />
          TabPrism
        </a>
        <a href="/#overview" aria-current={!workspace && current === "overview" ? "location" : undefined}>Overview</a>
        <a href="/#how" aria-current={current === "how" ? "location" : undefined}>How it works</a>
        <a href="/#benchmarks" aria-current={current === "benchmarks" ? "location" : undefined}>Benchmarks</a>
        <a className="repo" href="https://github.com/himanshu22ye/TabPrism">GitHub ↗</a>
        <a className="button" href="/workspace" aria-current={workspace ? "page" : undefined}>Workspace</a>
      </nav>
    </header>
  );
}

createRoot(document.getElementById("root")!).render(
  <>
    <Navigation />
    {workspace ? <Workspace /> : <Landing />}
  </>
);
