import { cp, mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { createHash } from "node:crypto";
import { dirname, join, posix, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { marked } from "marked";

import { articles, featuredPages, homeRail } from "./articles.mjs";
import { siteConfig } from "./config.mjs";
import { fetchReleases, formatReleaseDate } from "./releases.mjs";

const siteDir = dirname(fileURLToPath(import.meta.url));
const root = resolve(siteDir, "..");
const output = join(siteDir, "dist");
const skillDirectory = join(root, "skills", "runeconomy");
const skillSource = await readFile(join(skillDirectory, "SKILL.md"), "utf8");
const skillChecksum = createHash("sha256").update(skillSource).digest("hex");
const skillInstallCommand = "npx skills add ShreyanshMisra/runeconomy --skill runeconomy --all";
const mcpInstallCommand = "claude mcp add runeconomy -- runeconomy mcp";
const skillShortPrompt = "Use the RunEconomy skill, read-only first. Inspect my agent's entry point, check serving compatibility with runeconomy doctor, and propose the smallest paired experiment that tests latency and cost without hurting task success. Stop and show me the plan and cost before any paid or held-out run.";
const skillBootstrapPrompt = `Install the official RunEconomy skill for this project by running:
${skillInstallCommand}

Review the installed files, read the RunEconomy SKILL.md completely, and follow it for this task. Begin read-only. Inspect the repository and available inference evidence. Locate the real agent entry point and existing tracing, then explain the smallest integration before editing. Use from runeconomy.agent import Attempt in a runner-only wrapper or guard it with RUNECONOMY_STATUS_PATH in a shared entry point. Preserve normal execution, exit behavior, and tracing. Map only failure classes the repository can establish truthfully, and run a free compatibility trial with a local stub covering both entry-point paths before any benchmark. Initialize an agent-process workspace, run experiment validate, then run the read-only experiment plan check. Do not start paid compute, change a backend, consume held-out data, publish, or deploy without my explicit approval. Report what still requires my approval.`;

const primaryNavigation = [
  { route: "", label: "Home", key: "home" },
  { route: "start", label: "Start", key: "start" },
  { route: "doctor", label: "Doctor", key: "doctor" },
  { route: "agents", label: "Agents", key: "agents" },
  { route: "proofs", label: "Proofs", key: "proofs" },
  { route: "scoreboard", label: "Scoreboard", key: "scoreboard" },
  { route: "guides", label: "Guides", key: "guides" },
];

const referencePages = [
  {
    route: "proofs",
    source: "docs/proofs-and-studies.md",
    title: "Workflow latency and task success in Proofs 3 and 4",
    description: "Frozen experiments comparing online FP8 with BF16 and testing the effect of removing a search tool.",
    active: "proofs",
    kind: "reference",
  },
  {
    route: "start",
    source: "docs/getting-started.md",
    title: "Start with RunEconomy",
    description: "Install RunEconomy, run the offline proof, inspect vLLM and prepare a controlled experiment.",
    active: "start",
    kind: "guide",
  },
  {
    route: "staging-pilot",
    source: "docs/staging-pilot.md",
    title: "Run a staging gateway pilot",
    description: "Compare two serving configurations on a complete tool workflow, qualify the gateway and rehearse a rollback.",
    active: "start",
    kind: "guide",
  },
  {
    route: "proxy",
    source: "docs/proxy.md",
    title: "Capture inference through the local proxy",
    description: "Record OpenAI-compatible exchanges and prepare a controlled replay.",
    active: "start",
    kind: "guide",
  },
  {
    route: "cli",
    source: "docs/cli-reference.md",
    title: "CLI reference",
    description: "Commands, exit behavior and error contracts.",
    active: "start",
    kind: "reference",
  },
  {
    route: "experiments",
    source: "docs/experiment-format.md",
    title: "Experiment contract",
    description: "Workspaces, modes, validation, controls, execution and verdict semantics.",
    active: "start",
    kind: "reference",
  },
  {
    route: "compare",
    source: "docs/closed-loop-comparison.md",
    title: "Closed-loop comparison",
    description: "Run complete baseline and candidate agent processes with durable evidence.",
    active: "start",
    kind: "reference",
  },
  {
    route: "traces",
    source: "docs/trace-format.md",
    title: "Trace format",
    description: "Normalized requests, spans, dependencies and evidence quality.",
    active: "start",
    kind: "reference",
  },
  {
    route: "evidence",
    source: "docs/evidence-formats.md",
    title: "Evidence formats",
    description: "Capability grading and privacy boundaries for supported evidence sources.",
    active: "start",
    kind: "reference",
  },
  {
    route: "connectors",
    source: "docs/connectors.md",
    title: "Connector support",
    description: "Supported connectors, evidence boundaries and deferred integrations.",
    active: "start",
    kind: "reference",
  },
  {
    route: "troubleshooting",
    source: "docs/troubleshooting.md",
    title: "Troubleshooting",
    description: "Correct common setup, execution and evidence failures.",
    active: "start",
    kind: "reference",
  },
  {
    route: "privacy",
    source: "docs/privacy.md",
    title: "Privacy and support bundles",
    description: "Create a local diagnostic archive without copying private experiment content.",
    active: "start",
    kind: "reference",
  },
  {
    route: "compatibility",
    source: "docs/compatibility.md",
    title: "Live vLLM compatibility",
    description: "A dated compatibility contract containing only combinations tested live.",
    active: "start",
    kind: "reference",
  },
  {
    route: "alpha",
    source: "docs/alpha-release.md",
    title: "Alpha boundaries",
    description: "Current capabilities, migration notes, limitations and privacy boundaries.",
    active: "start",
    kind: "reference",
  },
];

const homePage = {
  route: "",
  source: "site/content/index.md",
  title: "Verify serving changes without breaking your agent",
  description: "Verify that a serving change or model migration makes your agent cheaper or faster without breaking it.",
  active: "home",
  kind: "home",
};

const demoPage = {
  route: "demo",
  source: "site/content/demo.md",
  title: "Real RunEconomy reports",
  description: "Open a verified speedup and a blocked regression, each generated from a frozen GPU run.",
  active: "",
  kind: "guide",
};

const notFoundPage = {
  route: "404",
  outputFile: "404.html",
  markdown: "# Page not found\n\nThis page does not exist or has moved. [Start with RunEconomy](/start/), read the [public proof](/proof/) or return to the [home page](/).",
  title: "Page not found",
  description: "This RunEconomy page does not exist or has moved.",
  active: "",
  kind: "not-found",
};

const releases = await fetchReleases(siteConfig.repository);
const currentVersion = releases.find((release) => (
  !release.prerelease && release.version === siteConfig.currentVersion
))?.version || siteConfig.fallbackStableVersion;

// A release-notes article takes its date from the matching GitHub release when
// one exists, so a newly published version is dated without editing this site.
const resolvedArticles = articles.map((article) => {
  const date = releases.find((release) => release.version === article.releaseVersion)?.date || article.date;
  return date ? { ...article, date, dateLabel: formatReleaseDate(date) } : article;
});

const articlePages = resolvedArticles.map((article) => ({
  ...article,
  active: article.primaryPage ? article.slug : "",
  kind: article.primaryPage ? "primary" : "article",
}));

const scoreboardPages = [{
  route: "study-3",
  source: "docs/study-3.md",
  title: "Hosted vs self-hosted order lookups",
  description: "Quality, latency and cost for 80 paired order lookups on hosted DeepSeek and self-hosted Qwen.",
  active: "scoreboard",
  kind: "reference",
}, {
  route: "scoreboard",
  source: "docs/scoreboard.md",
  title: "Verified decision cards",
  description: "Frozen RunEconomy decision records, one card each, with verdicts, gates and claim boundaries.",
  active: "scoreboard",
  kind: "reference",
}];

const guideGroups = {
  "Connect your agent": {backends: "Serving backends", mcp: "Model Context Protocol", "github-action": "GitHub Action"},
  "Understand a finding": {detectors: "Waste detectors", "detector-validation": "Detector validation"},
  "Design an experiment": {evaluators: "Evaluators", "load-pairing-and-tail-gates": "Load, pairing and tail gates"},
  "Read a result": {"decision-artifacts": "Decision artifacts"},
};
for (const [group, entries] of Object.entries(guideGroups)) {
  for (const [route, title] of Object.entries(entries)) {
    referencePages.push({route, title, source: `docs/${route}.md`, description: `${group} with RunEconomy.`,
                         active: "guides", kind: "reference", group});
  }
}
const guidesPage = {route: "guides", source: "site/content/guides.md", title: "Guides",
                    description: "Search RunEconomy guides by topic.", active: "guides", kind: "guide"};
const releaseArticles = resolvedArticles
  .filter((article) => article.releaseVersion)
  .sort((a, b) => b.releaseVersion.localeCompare(a.releaseVersion, "en", { numeric: true }));
const changelogPage = {
  route: "changelog",
  markdown: `# Changelog\n\nRelease notes for every RunEconomy version, newest first.\n\n${releaseArticles.map((article) => (
    `- [RunEconomy ${article.releaseVersion}](/${article.route}/)${article.dateLabel ? ` · ${article.dateLabel}` : article.status ? ` · ${article.status}` : ""}. ${article.description}`
  )).join("\n")}\n`,
  title: "Changelog",
  description: "Release notes for every RunEconomy version.",
  active: "guides",
  kind: "reference",
};
const pages = [homePage, guidesPage, demoPage, changelogPage, ...referencePages, ...scoreboardPages, ...articlePages];
const routeBySource = new Map(pages.filter((page) => page.source).map((page) => [page.source.replace(/^docs\//, ""), `/${page.route}/`]));
routeBySource.set("public-proof.md", "/proof/");
routeBySource.set("doctor.md", "/doctor/");
routeBySource.set("experiment-format.md", "/experiments/");
routeBySource.set("closed-loop-comparison.md", "/compare/");
routeBySource.set("trace-format.md", "/traces/");
routeBySource.set("evidence-formats.md", "/evidence/");
routeBySource.set("connectors.md", "/connectors/");
routeBySource.set("privacy.md", "/privacy/");
routeBySource.set("compatibility.md", "/compatibility/");
routeBySource.set("agent-skill.md", "/agents/");
routeBySource.set("getting-started.md", "/start/");
routeBySource.set("how-it-works.md", "/articles/how-runeconomy-works/");

function absoluteUrl(path) {
  if (!siteConfig.siteUrl) return null;
  return new URL(path, `${siteConfig.siteUrl.replace(/\/$/, "")}/`).toString();
}

// Links between published documents become site routes. Every other relative
// link points at a repository file that the site does not host, so it is
// rewritten to that file on GitHub instead of resolving to a missing page.
function rewriteLinks(markdown, source) {
  const sourceDirectory = posix.dirname(source);
  return markdown.replace(/\]\(([^)\s]+)\)/g, (match, link) => {
    if (/^(?:[a-z][a-z\d+.-]*:|\/|#)/i.test(link)) return match;
    const [target, hash = ""] = link.split("#", 2);
    const anchor = hash ? `#${hash}` : "";
    const route = routeBySource.get(target.replace(/^\.\//, ""));
    if (route) return `](${route}${anchor})`;
    const repositoryPath = posix.normalize(posix.join(sourceDirectory, target));
    if (repositoryPath.startsWith("..")) return match;
    if (repositoryPath.startsWith("site/assets/")) return `](/${repositoryPath.slice("site/".length)}${anchor})`;
    return `](${siteConfig.repository}/blob/main/${repositoryPath}${anchor})`;
  });
}

function icon(name) {
  const paths = {
    copy: '<rect x="5" y="5" width="10" height="10" rx="1"/><path d="M9 2h8a1 1 0 0 1 1 1v8"/>',
    github: '<path d="M12 2a10 10 0 0 0-3.16 19.49c.5.09.68-.22.68-.48v-1.87c-2.78.6-3.37-1.18-3.37-1.18-.45-1.16-1.11-1.47-1.11-1.47-.91-.62.07-.61.07-.61 1 .07 1.53 1.03 1.53 1.03.9 1.53 2.34 1.09 2.91.83.09-.65.35-1.09.64-1.34-2.22-.25-4.56-1.11-4.56-4.94 0-1.09.39-1.98 1.03-2.68-.1-.25-.45-1.27.1-2.64 0 0 .84-.27 2.75 1.02A9.6 9.6 0 0 1 12 6.82a9.6 9.6 0 0 1 2.5.34c1.91-1.29 2.75-1.02 2.75-1.02.55 1.37.2 2.39.1 2.64.64.7 1.03 1.59 1.03 2.68 0 3.84-2.34 4.68-4.57 4.93.36.31.68.92.68 1.85v2.77c0 .27.18.58.69.48A10 10 0 0 0 12 2Z"/>',
    package: '<path d="m4 7 8-4 8 4-8 4-8-4Z"/><path d="m4 7 8 4 8-4v10l-8 4-8-4V7Z"/><path d="M12 11v10"/>',
    download: '<path d="M12 3v12m0 0 5-5m-5 5-5-5"/><path d="M4 20h16"/>',
    twitter: '<path d="M22 4.5a9.6 9.6 0 0 1-2.8 1.36 4 4 0 0 0-7 2.68v.9A9.5 9.5 0 0 1 4 5.4s-3.6 8 4.5 11.6A10.4 10.4 0 0 1 2 18.8c8.1 4.5 18 0 18-10.3a4 4 0 0 0-.07-.74A6.9 6.9 0 0 0 22 4.5Z"/>',
    linkedin: '<path d="M16 8a6 6 0 0 1 6 6v7h-4v-7a2 2 0 0 0-4 0v7h-4v-7a6 6 0 0 1 6-6Z"/><rect x="2" y="9" width="4" height="12"/><circle cx="4" cy="4" r="2"/>',
    arrow: '<path d="M5 12h14m-5-5 5 5-5 5"/>',
  };
  return `<svg class="icon" viewBox="0 0 24 24" aria-hidden="true" focusable="false">${paths[name]}</svg>`;
}

function slugify(text) {
  return text.toLowerCase().replace(/<[^>]+>/g, "").replace(/&[a-z#\d]+;/g, "")
    .replace(/[^a-z\d\s-]/g, "").trim().replace(/\s+/g, "-").replace(/-+/g, "-");
}

// Give headings stable anchors. "Proof 3: verified" becomes #proof-3 and a
// numbered step such as "2. Audit one agent run" becomes #audit-one-agent-run.
function addHeadingIds(html) {
  const used = new Set([...html.matchAll(/\sid="([^"]+)"/g)].map((match) => match[1]));
  return html.replace(/<h([23])>([\s\S]*?)<\/h\1>/g, (match, level, inner) => {
    const text = inner.replace(/<[^>]+>/g, "").replace(/^\d+\.\s+/, "");
    const base = slugify(text.split(/:|·/)[0]) || "section";
    let id = base;
    for (let index = 2; used.has(id); index += 1) id = `${base}-${index}`;
    used.add(id);
    return `<h${level} id="${id}">${inner}</h${level}>`;
  });
}

const verdicts = ["verified", "regression", "inconclusive", "invalid"];
function decorateVerdicts(html) {
  return html.replace(new RegExp(`<strong>(${verdicts.join("|")})</strong>`, "g"),
    (_match, verdict) => `<strong class="verdict-text verdict-${verdict}">${verdict}</strong>`);
}

function addDigestCopyButtons(html) {
  return html.replace(/<a href="([^"]+)"><code>([^<]+)<\/code><\/a> <code>(sha256:[0-9a-f]{64})<\/code>/g,
    (match, href, path, digest) => `${match} <button type="button" class="copy-button copy-digest" data-copy data-copy-text="${escapeAttribute(`${href} ${digest}`)}" aria-label="Copy the link and SHA-256 digest of ${escapeAttribute(path)}">${icon("copy")}<span data-copy-label aria-live="polite">Copy link and digest</span></button>`);
}

function escapeAttribute(value) {
  return value.replaceAll("&", "&amp;").replaceAll('"', "&quot;").replaceAll("<", "&lt;");
}

function sidebar(active) {
  const links = primaryNavigation.map((item) => {
    const current = item.key === active;
    return `<a href="/${item.route ? `${item.route}/` : ""}"${current ? ' aria-current="page"' : ""}>${item.label}</a>`;
  }).join("");
  return `<aside class="sidebar">
    <a class="wordmark" href="/" aria-label="RunEconomy home"><span class="wordmark-mark">R/E</span><span>RunEconomy</span></a>
    <nav class="primary-nav" aria-label="Primary">${links}</nav>
    <div class="sidebar-secondary">
      <a href="${siteConfig.repository}">GitHub</a>
      <a href="${siteConfig.pypi}">PyPI</a>
      <span>v${siteConfig.currentVersion}</span>
    </div>
  </aside>`;
}

function mobileHeader(active) {
  const links = primaryNavigation.map((item) => {
    const current = item.key === active;
    return `<a href="/${item.route ? `${item.route}/` : ""}"${current ? ' aria-current="page"' : ""}>${item.label}</a>`;
  }).join("");
  return `<header class="mobile-header">
    <a class="mobile-wordmark" href="/">RunEconomy</a>
    <button class="menu-button" type="button" aria-expanded="false" aria-controls="mobile-menu" data-menu-button>
      <span>Menu</span><span class="menu-lines" aria-hidden="true"></span>
    </button>
    <nav id="mobile-menu" class="mobile-menu" aria-label="Primary" data-mobile-menu hidden>${links}</nav>
  </header>`;
}

function metadata(page) {
  if (!page.type && !page.status && !page.dateLabel) return "";
  const date = page.date ? `<time datetime="${page.date}">${page.dateLabel}</time>` : `<span>${page.status}</span>`;
  return `<div class="article-meta"><span>${page.type || "Documentation"}</span>${date}</div>`;
}

function enhanceCodeBlocks(html) {
  return html.replace(/<pre><code([^>]*)>([\s\S]*?)<\/code><\/pre>/g, (_match, attrs, body) => (
    `<div class="code-block"><button type="button" class="copy-button copy-button-code" data-copy data-copy-code aria-label="Copy command">${icon("copy")}<span data-copy-label aria-live="polite">Copy</span></button><pre><code${attrs}>${body}</code></pre></div>`
  ));
}

function articleRail() {
  const entries = new Map([...resolvedArticles, ...featuredPages].map((entry) => [entry.slug, entry]));
  const cards = homeRail.map((slug) => {
    const article = entries.get(slug);
    if (!article) throw new Error(`home rail entry ${slug} is not an article or featured page`);
    const date = article.date ? `<time datetime="${article.date}">${article.dateLabel}</time>` : "";
    return `<article class="rail-card">
      <a href="/${article.route}/" aria-label="${article.title}">
        <img src="${article.thumbnail}" alt="${article.thumbnailAlt}" width="640" height="400">
        <div class="rail-card-body">
          <div class="rail-card-meta"><span>${article.type}</span>${date}</div>
          <h3>${article.title}</h3>
          <p>${article.description}</p>
          <span class="text-link">Read article ${icon("arrow")}</span>
        </div>
      </a>
    </article>`;
  }).join("");
  return `<section class="rail-section" aria-labelledby="from-runeconomy">
    <div class="section-label-row">
      <h2 id="from-runeconomy">From RunEconomy</h2>
      <div class="rail-controls" data-rail-controls="article-rail" aria-label="Article rail controls">
        <button type="button" data-direction="previous" aria-label="Previous articles">${icon("arrow")}</button>
        <button type="button" data-direction="next" aria-label="Next articles">${icon("arrow")}</button>
      </div>
    </div>
    <div class="article-rail" id="article-rail" tabindex="0" aria-label="RunEconomy articles">${cards}</div>
    <p class="rail-more"><a href="/changelog/">All release notes</a></p>
  </section>`;
}

function installStrip() {
  const audit = 'runeconomy proxy --upstream "$OPENAI_BASE_URL" --audit';
  return `<section class="install-section hero-install" aria-labelledby="install-heading">
    <div class="hero-actions">
      <a class="hero-cta" href="/start/#audit-one-agent-run">Audit an agent run in 60 seconds ${icon("arrow")}</a>
      <a class="hero-secondary" href="/demo/">Inspect a real report</a>
      <a class="hero-secondary" href="/agents/">Add to Claude Code or Codex</a>
    </div>
    <div class="install-copy">
      <p class="eyebrow" id="install-heading">Install and audit</p>
      <p>Point your agent at the printed loopback URL, run one workflow and press Ctrl-C. The audit stays on your machine.</p>
    </div>
    <div class="install-options">
      <div class="install-command">
        <span class="command-label">Current release ${currentVersion}</span>
        <code>python -m pip install runeconomy==${currentVersion}</code>
        <button type="button" class="copy-button" data-copy data-copy-text="python -m pip install runeconomy==${currentVersion}" aria-label="Copy current release install command">${icon("copy")}<span data-copy-label aria-live="polite">Copy</span></button>
      </div>
      <div class="install-command">
        <span class="command-label">Audit one workflow</span>
        <code>${escapeAttribute(audit)}</code>
        <button type="button" class="copy-button" data-copy data-copy-text="${escapeAttribute(audit)}" aria-label="Copy the audit command">${icon("copy")}<span data-copy-label aria-live="polite">Copy</span></button>
      </div>
    </div>
    <div class="install-links" aria-label="Package links">
      <a href="${siteConfig.pypi}">${icon("package")}<span>PyPI</span></a>
      <a href="${siteConfig.repository}">${icon("github")}<span>GitHub</span></a>
    </div>
  </section>`;
}

function homeFooter() {
  return `<footer class="home-footer">
    <p>Maintained by Shrey</p>
    <nav aria-label="Shrey's profiles">
      <a href="${siteConfig.owner.x}">${icon("twitter")}<span>Twitter</span></a>
      <a href="${siteConfig.owner.github}">${icon("github")}<span>GitHub</span></a>
      <a href="${siteConfig.owner.linkedin}">${icon("linkedin")}<span>LinkedIn</span></a>
    </nav>
  </footer>`;
}

function agentActions() {
  return `<section class="resource-actions" aria-label="Agent skill actions">
    <div><p class="eyebrow">Canonical source</p><p>The install, download and checksum are generated from the repository's complete <code>skills/runeconomy</code> directory.</p></div>
    <div class="action-row">
      <button type="button" class="action-button" data-copy data-copy-text="${escapeAttribute(mcpInstallCommand)}">${icon("copy")}<span data-copy-label aria-live="polite">Copy MCP command</span></button>
      <button type="button" class="action-button" data-copy data-copy-text="${escapeAttribute(skillInstallCommand)}">${icon("copy")}<span data-copy-label aria-live="polite">Copy install command</span></button>
      <button type="button" class="action-button" data-copy data-copy-text="${escapeAttribute(skillShortPrompt)}">${icon("copy")}<span data-copy-label aria-live="polite">Copy short prompt</span></button>
      <button type="button" class="action-button" data-copy data-copy-text="${escapeAttribute(skillBootstrapPrompt)}">${icon("copy")}<span data-copy-label aria-live="polite">Copy bootstrap prompt</span></button>
      <a class="action-button" href="/skills/latest/SKILL.md">${icon("arrow")}<span>View skill</span></a>
      <a class="action-button" href="/skills/latest/SKILL.md" download>${icon("download")}<span>Download skill</span></a>
      <a class="action-button" href="${siteConfig.repository}/tree/main/skills/runeconomy">${icon("github")}<span>View source</span></a>
    </div>
    <p class="skill-checksum"><a href="/skills/latest/SHA256SUMS">Verify SHA-256</a> <code>${skillChecksum}</code></p>
  </section>`;
}

function articleLead(page) {
  if (!page.thumbnail) return "";
  return `<figure class="article-lead">
    <img src="${page.thumbnail}" alt="${page.thumbnailAlt}" width="640" height="400">
    <figcaption>${page.description}</figcaption>
  </figure>`;
}

function sourceLink(page) {
  if (page.kind !== "article" || !page.source) return "";
  return `<p class="view-source"><a href="${siteConfig.repository}/blob/main/${page.source}">View article source</a></p>`;
}

function head(page) {
  const notFound = page.kind === "not-found";
  const canonical = notFound ? null : absoluteUrl(`/${page.route ? `${page.route}/` : ""}`);
  const socialImage = absoluteUrl(page.thumbnail || siteConfig.defaultSocialImage);
  return `<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="description" content="${page.description}">
  <meta name="theme-color" content="#f4f1ea">
  <meta property="og:type" content="${page.kind === "article" ? "article" : "website"}">
  <meta property="og:site_name" content="RunEconomy">
  <meta property="og:title" content="${page.title}">
  <meta property="og:description" content="${page.description}">
  ${canonical ? `<link rel="canonical" href="${canonical}"><meta property="og:url" content="${canonical}">` : ""}
  ${notFound ? '<meta name="robots" content="noindex">' : ""}
  ${socialImage ? `<meta property="og:image" content="${socialImage}"><meta property="og:image:width" content="1280"><meta property="og:image:height" content="800">` : ""}
  <meta name="twitter:card" content="${socialImage ? "summary_large_image" : "summary"}">
  <meta name="twitter:title" content="${page.title}">
  <meta name="twitter:description" content="${page.description}">
  ${socialImage ? `<meta name="twitter:image" content="${socialImage}">` : ""}
  <title>${page.title} · RunEconomy</title>
  <link rel="icon" href="/favicon.svg" type="image/svg+xml">
  <link rel="stylesheet" href="/assets/site.css">
</head>`;
}

function layout(page, content) {
  const isHome = page.kind === "home";
  const bodyClass = isHome ? "home-page" : page.kind === "article" ? "article-page" : "documentation-page";
  const extras = isHome
    ? `${articleRail()}${homeFooter()}`
    : page.route === "agents"
      ? agentActions()
      : "";
  let renderedContent = page.thumbnail
    ? content.replace("</h1>", `</h1>${articleLead(page)}`)
    : content;
  if (isHome) {
    if (!renderedContent.includes("<!-- INSTALL -->")) {
      throw new Error("home page is missing its install marker");
    }
    renderedContent = renderedContent.replace("<!-- INSTALL -->", installStrip());
  }
  return `<!doctype html>
<html lang="en">
${head(page)}
<body class="${bodyClass}">
  <a class="skip-link" href="#main-content">Skip to content</a>
  ${sidebar(page.active)}
  ${mobileHeader(page.active)}
  <main id="main-content" class="site-main">
    <article class="content ${page.kind === "article" ? "article-content" : ""}">
      ${metadata(page)}
      ${renderedContent}
      ${sourceLink(page)}
    </article>
    ${extras}
  </main>
  <script src="/assets/site.js" defer></script>
</body>
</html>`;
}

function redirectPage(target) {
  const absolute = absoluteUrl(target);
  return `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta http-equiv="refresh" content="0; url=${target}">${absolute ? `<link rel="canonical" href="${absolute}">` : ""}<title>Moved · RunEconomy</title></head><body><main><h1>This page moved</h1><p><a href="${target}">Continue to the new page</a>.</p></main></body></html>`;
}

await rm(output, { recursive: true, force: true });
await mkdir(join(output, "assets", "thumbnails"), { recursive: true });
await mkdir(join(output, "skills", "latest"), { recursive: true });
await mkdir(join(output, "skills", siteConfig.currentVersion), { recursive: true });
await cp(join(siteDir, "site.css"), join(output, "assets", "site.css"));
await cp(join(siteDir, "site.js"), join(output, "assets", "site.js"));
await cp(join(siteDir, "favicon.svg"), join(output, "favicon.svg"));
await cp(join(root, "skills", "runeconomy", "SKILL.md"), join(output, "assets", "runeconomy-skill.md"));
await cp(skillDirectory, join(output, "skills", "latest"), { recursive: true });
await cp(skillDirectory, join(output, "skills", siteConfig.currentVersion), { recursive: true });
await writeFile(join(output, "skills", "latest", "SHA256SUMS"), `${skillChecksum}  SKILL.md\n`);
await writeFile(join(output, "skills", siteConfig.currentVersion, "SHA256SUMS"), `${skillChecksum}  SKILL.md\n`);
await writeFile(join(output, "llms.txt"), `# RunEconomy\n\n- Start: /start/\n- Guides: /guides/\n- Decision cards: /scoreboard/\n- Evidence: /evidence/\n- Experiments: /experiments/\n- Connectors: /connectors/\n- Agent skill: /skills/latest/SKILL.md\n`);
const skillReferences = ["evidence-imports.md", "experiment-contract.md", "verdicts.md", "privacy.md", "troubleshooting.md"];
const fullSkill = [skillSource, ...await Promise.all(skillReferences.map(async (name) => `\n\n${await readFile(join(skillDirectory, "references", name), "utf8")}`))].join("");
await writeFile(join(output, "llms-full.txt"), fullSkill);
await cp(join(siteDir, "assets", "thumbnails"), join(output, "assets", "thumbnails"), { recursive: true });
await cp(join(siteDir, "assets", "cards"), join(output, "assets", "cards"), { recursive: true });
// Generated reports are standalone documents. Each copy on the site gets a
// slim bar back to RunEconomy and, for reports rendered before the verdict
// banner existed, the same banner the current report template emits.
const reportChrome = `<style>
.report-back { display: flex; gap: 14px; padding: 8px 16px; border-bottom: 1px solid #d6d3d1; background: #f5f5f4; font: 13px/1.4 Arial, Helvetica, sans-serif; }
.report-back a { color: #292524; }
.verdict-banner { display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 12px; max-width: none; margin: 14px 0 0; padding: 12px 14px; border-left: 6px solid #57534e; background: #f5f5f4; color: #292524; }
.verdict-banner strong { font: 700 22px/1.2 Georgia, "Times New Roman", serif; }
.verdict-banner-label { font-size: 12px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; }
.verdict-banner a { margin-left: auto; color: inherit; font-size: 13px; }
.verdict-banner-verified { border-color: #14532d; background: #ecf6ef; color: #14532d; }
.verdict-banner-regression { border-color: #9a3412; background: #fbefe8; color: #9a3412; }
@media (prefers-color-scheme: dark) {
  .report-back { background: #1c1917; border-color: #44403c; }
  .report-back a { color: #e7e5e4; }
  .verdict-banner { background: #292524; color: #e7e5e4; border-color: #a8a29e; }
  .verdict-banner-verified { background: #0f2a1a; color: #a7e3bb; border-color: #4ade80; }
  .verdict-banner-regression { background: #2d160c; color: #fdba8c; border-color: #fb923c; }
}
</style>`;

function siteReport(html) {
  let page = html.replace("</head>", `${reportChrome}</head>`)
    .replace("<body>", '<body>\n<nav class="report-back" aria-label="RunEconomy"><a href="/demo/">All demo reports</a><a href="/">RunEconomy home</a></nav>');
  if (!page.includes('class="verdict-banner')) {
    const status = page.match(/<p class="canonical-status">Verdict: ([^<]+)<\/p>/)?.[1];
    const message = page.match(/<p class="verdict-message">([^<]+)<\/p>/)?.[1];
    if (!status || !message) throw new Error("report has no recorded verdict to show in its banner");
    const banner = `<p class="verdict-banner verdict-banner-${status.toLowerCase()}"><span class="verdict-banner-label">Verdict:</span> <strong>${status}</strong> <span class="verdict-banner-message">${message}</span> <a href="#verdict-heading">Why</a></p>`;
    page = page.replace("</h1>", `</h1>${banner}`);
  }
  return page;
}

const demoReports = [
  ["proof-1", join(siteDir, "static", "demo", "index.html")],
  ["proof-3", join(root, "docs", "proof-records", "proof-3-report.html")],
  ["proof-4", join(root, "docs", "proof-records", "proof-4-report.html")],
];
for (const [name, source] of demoReports) {
  await mkdir(join(output, "demo", name), { recursive: true });
  await writeFile(join(output, "demo", name, "index.html"), siteReport(await readFile(source, "utf8")));
}

for (const page of pages) {
  const markdown = page.markdown ?? await readFile(join(root, page.source), "utf8");
  const rendered = await marked.parse(rewriteLinks(markdown, page.source ?? "site/content/generated.md"), { gfm: true });
  let content = decorateVerdicts(addHeadingIds(enhanceCodeBlocks(rendered)));
  if (page.route === "scoreboard") content = addDigestCopyButtons(content);
  if (page.route === "guides") {
    content += '<label for="guide-search">Search guides</label> <input type="search" id="guide-search">';
    const groups = [...Object.keys(guideGroups), "Getting started and reference"];
    for (const group of groups) {
      const entries = referencePages.filter((entry) => (entry.group || groups.at(-1)) === group);
      content += `<section data-guide-group><h2>${group}</h2><ul>${entries.map((entry) =>
        `<li><a href="/${entry.route}/">${entry.title}</a></li>`).join("")}</ul></section>`;
    }
    content += '<p id="no-guides" role="status" hidden>No matching guides.</p>';
  }
  const directory = page.route ? join(output, page.route) : output;
  await mkdir(directory, { recursive: true });
  await writeFile(join(directory, "index.html"), layout(page, content));
}

// Vercel serves a root 404.html for any path that does not match a page.
await writeFile(
  join(output, notFoundPage.outputFile),
  layout(notFoundPage, await marked.parse(notFoundPage.markdown, { gfm: true })),
);

const redirects = [
  ["getting-started", "/start/"],
  ["skill", "/agents/"],
  ["how-it-works", "/articles/how-runeconomy-works/"],
];
for (const [from, target] of redirects) {
  const directory = join(output, from);
  await mkdir(directory, { recursive: true });
  await writeFile(join(directory, "index.html"), redirectPage(target));
}

console.log(`Built ${pages.length} pages, a 404 page and ${redirects.length} redirects in ${output}`);
