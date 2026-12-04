#!/usr/bin/env node
import { createHash } from "crypto"
import { readFileSync, writeFileSync } from "fs"

const [headPath, scriptPath] = process.argv.slice(2)
if (!headPath || !scriptPath) {
  console.error("Usage: node patch-quartz-head.mjs <Head.tsx> <sidebar-collapse.js>")
  process.exit(1)
}

const scriptContent = readFileSync(scriptPath, "utf8")
const scriptVersion = createHash("sha256").update(scriptContent).digest("hex").slice(0, 8)

const headSource = readFileSync(headPath, "utf8")
const anchor = "        {css.map((resource) => CSSResourceToStyleElement(resource, true))}"

if (!headSource.includes(anchor)) {
  console.error(`Expected anchor not found in ${headPath}`)
  process.exit(1)
}

const foucInitScript =
  'try{if(localStorage.getItem("concept-library-sidebar")==="collapsed"){document.documentElement.setAttribute("data-sidebar","collapsed")}}catch(e){}'

const injection = [
  "        <script",
  '          data-persist="true"',
  `          dangerouslySetInnerHTML={{ __html: ${JSON.stringify(foucInitScript)} }}`,
  "        />",
  `        <script src={\`\${joinSegments(baseDir, "static/sidebar-collapse.js")}?v=${scriptVersion}\`} defer data-persist="true" />`,
  anchor,
].join("\n")

writeFileSync(headPath, headSource.replace(anchor, injection), "utf8")
