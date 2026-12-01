import { access, readFile, readdir } from "node:fs/promises";
import { join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { articles } from "./articles.mjs";
import { siteConfig } from "./config.mjs";

const siteDir = resolve(fileURLToPath(new URL(".", import.meta.url)));
const root = resolve(siteDir, "..");
const output = join(siteDir, "dist");
const failures = [];
const retiredTerm = new RegExp("negative" + "[ _-]?split|negative" + "split", "i");
const unmeasuredClaims = [
  /95% filtered out/i,
  /40% hit-rate loss/i,
  /35% savings/i,
  /60(?:-|–)80% bill cut/i,
];

async function htmlFiles(directory) {
  const entries = await readdir(directory, { withFileTypes: true });
  const nested = await Promise.all(entries.map((entry) => {
    const path = join(directory, entry.name);
    return entry.isDirectory() ? htmlFiles(path) : path.endsWith(".html") ? [path] : [];
  }));
  return nested.flat();
}

function visibleProse(html) {
  return html
    .replace(/<(style|script|pre|code|svg)\b[^>]*>[\s\S]*?<\/\1>/gi, " ")
    .replace(/&(?:[a-z]+|#\d+|#x[a-f\d]+);/gi, " ")
    .replace(/<[^>]+>/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function routeFor(file) {
  const value = relative(output, file).replace(/\\/g, "/").replace(/index\.html$/, "");
  return value ? `/${value}` : "/";
}

const files = await htmlFiles(output);
const routes = new Set(files.map(routeFor));
const requiredRoutes = [
  "/", "/start/", "/doctor/", "/agents/", "/proof/", "/experiments/",
  "/compare/", "/traces/", "/cli/", "/proxy/", "/troubleshooting/", "/alpha/",
  "/evidence/", "/connectors/", "/privacy/", "/compatibility/",
  "/articles/0-2-0a2/", "/articles/0-2-0a3/", "/articles/0-2-0/",
  "/articles/0-2-1/", "/guides/", "/scoreboard/", "/backends/", "/evaluators/", "/mcp/",
  "/decision-artifacts/", "/detector-validation/", "/detectors/", "/github-action/", "/load-pairing-and-tail-gates/",
  "/articles/0-2-2/",
  "/articles/proof-2-fp8-near-miss/", "/demo/", "/demo/proof-1/", "/demo/proof-3/", "/demo/proof-4/",
  "/changelog/", "/study-3/",
  "/articles/how-runeconomy-works/", "/getting-started/", "/skill/",
  "/how-it-works/", "/404.html",
];
for (const route of requiredRoutes) {
  if (!routes.has(route)) failures.push(`missing required route ${route}`);
}

for (const file of files) {
  const html = await readFile(file, "utf8");
  const route = routeFor(file);
  const prose = visibleProse(html);
  const h1Count = (html.match(/<h1\b/g) || []).length;
  if (h1Count !== 1) failures.push(`${route}: expected one h1, found ${h1Count}`);
  const ids = [...html.matchAll(/\sid="([^"]+)"/g)].map((match) => match[1]);
  if (new Set(ids).size !== ids.length) failures.push(`${route}: duplicate element id`);
  if ((html.match(/<main\b/g) || []).length !== 1) failures.push(`${route}: expected one main landmark`);
  for (const match of html.matchAll(/<img\b[^>]*>/g)) {
    if (!/\salt="[^"]*"/.test(match[0])) failures.push(`${route}: image without alt text`);
  }
  if (retiredTerm.test(html)) failures.push(`${route}: retired terminology`);
  for (const claim of unmeasuredClaims) {
    if (claim.test(prose)) failures.push(`${route}: unmeasured numeric claim ${claim}`);
  }
  if (prose.includes("—")) failures.push(`${route}: em dash in visible prose`);
  if (prose.includes(";")) failures.push(`${route}: semicolon in visible prose`);
  if (/\b(INVALID|VERIFIED|REGRESSION|INCONCLUSIVE)\b/.test(prose)) failures.push(`${route}: all-caps verdict`);
  if (/\bupcoming\b/i.test(html)) failures.push(`${route}: describes something as upcoming`);
  if (/docs\/internal|(?:^|[/"\s])artifacts\/|modal\.direct|\/Users\/|Authorization:\s*Bearer/i.test(html)) failures.push(`${route}: private path or endpoint marker`);
  if (/source-note|Repository source:/.test(html)) failures.push(`${route}: obsolete global source note`);
  if (/<(?:script|img)[^>]+src="https?:|<link(?![^>]*rel="canonical")[^>]+href="https?:/i.test(html)) failures.push(`${route}: remote runtime asset`);
  for (const match of html.matchAll(/<meta (?:property="og:image"|name="twitter:image") content="([^"]+)"/g)) {
    const image = new URL(match[1]);
    if (!image.pathname.endsWith(".png")) failures.push(`${route}: social image must be a PNG`);
    try {
      await access(join(output, image.pathname.slice(1)));
    } catch {
      failures.push(`${route}: missing social image ${image.pathname}`);
    }
  }
  if (/@import\s+url|googletagmanager|analytics/i.test(html)) failures.push(`${route}: remote font or tracker`);
  const primary = html.match(/<nav class="primary-nav"[\s\S]*?<\/nav>/)?.[0];
  if (!route.startsWith("/demo/proof-") && !route.includes("getting-started") && !route.includes("skill/") && !route.includes("how-it-works")) {
    const labels = [...(primary || "").matchAll(/<a[^>]*>([^<]+)<\/a>/g)].map((match) => match[1]);
    if (labels.join("|") !== "Home|Start|Doctor|Agents|Proofs|Scoreboard|Guides") failures.push(`${route}: primary navigation differs`);
  }
  for (const match of html.matchAll(/(?:href|src)="([^"]+)"/g)) {
    const target = match[1].split("#", 1)[0];
    if (!target || target.startsWith("http") || target.startsWith("mailto:") || target.startsWith("data:")) continue;
    if (!target.startsWith("/")) {
      failures.push(`${route}: relative link ${target} does not resolve on the site`);
      continue;
    }
    if (target.startsWith("/assets/") || target.startsWith("/skills/") || target.startsWith("/llms") || target === "/favicon.svg") {
      try {
        await access(join(output, target.slice(1)));
      } catch {
        failures.push(`${route}: missing asset ${target}`);
      }
    } else if (!routes.has(target)) {
      failures.push(`${route}: missing internal route ${target}`);
    }
  }
  for (const match of html.matchAll(/<link rel="canonical" href="([^"]+)"/g)) {
    if (!/^https:\/\//.test(match[1])) failures.push(`${route}: canonical URL is not absolute`);
  }
}

const home = await readFile(join(output, "index.html"), "utf8");
for (const target of [siteConfig.repository, siteConfig.pypi, siteConfig.owner.x, siteConfig.owner.github, siteConfig.owner.linkedin]) {
  if (!home.includes(`href="${target}"`)) failures.push(`home: missing verified external target ${target}`);
}
for (const marker of ["data-menu-button", "data-copy", "article-rail", "Maintained by Shrey"]) {
  if (!home.includes(marker)) failures.push(`home: missing interaction marker ${marker}`);
}
for (const marker of [
  "Verify that a serving change or model migration makes your agent cheaper or",
  "Proof 1", "Proof 2 near-miss", "Open the real reports", "Proof 3", "Proof 4", "Study 3",
  "Audit an agent run in 60 seconds", "runeconomy proxy --upstream", "--audit", "Current scope",
  "verdict-verified", "verdict-regression", "verdict-invalid",
  "BF16", "FP8", "AWQ", "NVFP4", "hosted API", "self-hosted open weights",
  "vllm bench serve", "GuideLLM", "AIPerf", "Braintrust", "Promptfoo",
  "Inspect AI", "Langfuse", "Phoenix", "LangSmith", "Prefixwise",
  "Not designed for", "runeconomy==",
]) {
  if (!home.includes(marker)) failures.push(`home: missing positioning marker ${marker}`);
}
const start = await readFile(join(output, "start", "index.html"), "utf8");
const startProse = visibleProse(start);
if (!start.includes("127.0.0.1:8765")) failures.push("start: missing tutorial endpoint");
if (!start.includes('id="audit-one-agent-run"')) failures.push("start: missing the audit section the home page links to");
for (const marker of [
  "Ordinary OpenTelemetry or OpenInference evidence",
  "unresolved workspace",
  "not a relabelled historical trace",
]) {
  if (!startProse.includes(marker)) failures.push(`start: missing tutorial guidance ${marker}`);
}

const proof = await readFile(join(output, "proof", "index.html"), "utf8");
for (const marker of ["79.61%", "0.8308031360405823", "negative 12.55 percentage points", "+105", "9 ms lower", "62 ms lower", "Result not verified", "Verdict: Invalid", "consumed"]) {
  if (!proof.includes(marker)) failures.push(`proof: missing frozen marker ${marker}`);
}
const proof2 = await readFile(join(output, "articles", "proof-2-fp8-near-miss", "index.html"), "utf8");
for (const marker of ["179 completed attempts out of 180", "-391.080 ms", "[-398.606, -383.554] ms", "invalid", "shared application failure", "zero failures"]) {
  if (!proof2.includes(marker)) failures.push(`proof 2: missing frozen marker ${marker}`);
}
const demo = await readFile(join(output, "demo", "proof-1", "index.html"), "utf8");
for (const marker of ["RunEconomy Experiment Report", "Verdict: Invalid", "79.61%", "+105", "9 ms lower", "62 ms lower"]) {
  if (!demo.includes(marker)) failures.push(`demo: missing bundled report marker ${marker}`);
}
const demoLanding = await readFile(join(output, "demo", "index.html"), "utf8");
for (const marker of ['href="/demo/proof-3/"', 'href="/demo/proof-4/"', 'href="/demo/proof-1/"', "verdict-verified", "verdict-regression"]) {
  if (!demoLanding.includes(marker)) failures.push(`demo: landing page missing ${marker}`);
}
for (const [name, status] of [["proof-1", "invalid"], ["proof-3", "verified"], ["proof-4", "regression"]]) {
  const report = await readFile(join(output, "demo", name, "index.html"), "utf8");
  const banner = report.indexOf(`verdict-banner verdict-banner-${status}`);
  if (banner < 0 || banner > report.indexOf('id="intervention-heading"')) failures.push(`demo/${name}: verdict banner must lead the report`);
  if (!report.includes('href="/demo/"')) failures.push(`demo/${name}: missing link back to the site`);
}
const scoreboard = await readFile(join(output, "scoreboard", "index.html"), "utf8");
for (const marker of ["/assets/cards/proof-3.png", "/assets/cards/proof-4.png", "/assets/cards/study-3.png", "Copy link and digest", "43.7% to 64.0%", "Study 3"]) {
  if (!scoreboard.includes(marker)) failures.push(`scoreboard: missing ${marker}`);
}
if (/\d\.\d{6,}/.test(visibleProse(scoreboard))) failures.push("scoreboard: unrounded number in visible prose");
const changelog = await readFile(join(output, "changelog", "index.html"), "utf8");
for (const article of articles.filter((entry) => entry.releaseVersion)) {
  if (!changelog.includes(`href="/${article.route}/"`)) failures.push(`changelog: missing ${article.releaseVersion}`);
}

const builtSkill = await readFile(join(output, "assets", "runeconomy-skill.md"));
const sourceSkill = await readFile(join(root, "skills", "runeconomy", "SKILL.md"));
if (!builtSkill.equals(sourceSkill)) failures.push("skill download differs from canonical repository source");
for (const version of ["latest", siteConfig.currentVersion]) {
  const versionedSkill = await readFile(join(output, "skills", version, "SKILL.md"));
  if (!versionedSkill.equals(sourceSkill)) failures.push(`${version}: versioned skill differs from canonical source`);
  for (const reference of ["evidence-imports.md", "experiment-contract.md", "verdicts.md", "privacy.md", "troubleshooting.md"]) {
    const builtReference = await readFile(join(output, "skills", version, "references", reference));
    const sourceReference = await readFile(join(root, "skills", "runeconomy", "references", reference));
    if (!builtReference.equals(sourceReference)) failures.push(`${version}: ${reference} differs from canonical source`);
  }
}
const agentsPage = await readFile(join(output, "agents", "index.html"), "utf8");
for (const marker of [
  "npx skills add ShreyanshMisra/runeconomy --skill runeconomy --all",
  "Copy install command",
  "Copy bootstrap prompt",
  "Copy short prompt",
  "Copy MCP command",
  "claude mcp add runeconomy -- runeconomy mcp",
  "/skills/latest/SKILL.md",
  "Verify SHA-256",
  "from runeconomy.agent import Attempt",
  "experiment plan",
  "free compatibility trial",
]) {
  if (!agentsPage.includes(marker)) failures.push(`agents: missing skill action ${marker}`);
}
for (const file of ["llms.txt", "llms-full.txt"]) {
  try {
    await access(join(output, file));
  } catch {
    failures.push(`missing ${file}`);
  }
}

const siteCss = await readFile(join(output, "assets", "site.css"), "utf8");
for (const marker of [
  "@media (prefers-reduced-motion: reduce)",
  "scroll-snap-type: inline proximity",
  "touch-action: pan-x",
  ":focus-visible",
  "overflow-x: clip",
]) {
  if (!siteCss.includes(marker)) failures.push(`site.css: missing accessibility marker ${marker}`);
}
const siteJs = await readFile(join(output, "assets", "site.js"), "utf8");
for (const marker of ["menuButton.focus()", "(min-width: 721px)"]) {
  if (!siteJs.includes(marker)) failures.push(`site.js: missing navigation behavior ${marker}`);
}

const release = articles.find((article) => article.slug === "release-0-2-0a2");
if (release?.date !== "2026-11-14" || release?.dateLabel !== "November 14, 2026") {
  failures.push("0.2.0a2 release date differs from the GitHub release");
}
const currentRelease = articles.find((article) => article.slug === "release-0-2-0");
const preparedRelease = articles.find((article) => article.slug === "release-0-4-0");
if (preparedRelease?.releaseVersion !== siteConfig.currentVersion || preparedRelease?.status !== "Prepared release") {
  failures.push("current release article is not the prepared package release");
}
if (currentRelease?.status !== "Previous release") {
  failures.push("0.2.0 article is not marked as the previous package release");
}
const notFound = await readFile(join(output, "404.html"), "utf8");
if (!notFound.includes('content="noindex"') || notFound.includes('rel="canonical"')) {
  failures.push("404: must be excluded from indexing and carry no canonical URL");
}
if (!home.includes(`Current release ${siteConfig.currentVersion}`) || !home.includes(`runeconomy==${siteConfig.currentVersion}`)) {
  failures.push("home: current install command differs from the package version");
}
if (home.includes(`--pre runeconomy==${siteConfig.currentVersion}`)) {
  failures.push("home: current release incorrectly requires prerelease installation");
}

for (const [route, target] of [["getting-started", "/start/"], ["skill", "/agents/"], ["how-it-works", "/articles/how-runeconomy-works/"]]) {
  const html = await readFile(join(output, route, "index.html"), "utf8");
  if (!html.includes(`url=${target}`) || !html.includes(`href="${target}"`)) failures.push(`${route}: redirect target mismatch`);
}

if (failures.length) {
  console.error(failures.join("\n"));
  process.exit(1);
}
console.log(`Checked ${files.length} pages, routes, links, prose, assets and privacy boundaries`);
