import { createServer } from "node:http";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const require = createRequire(new URL("./.quartz-runtime/package.json", import.meta.url));
const serve = require("serve-handler");
const publicDirectory = fileURLToPath(new URL("./public/", import.meta.url));
const port = Number(process.argv[2] ?? 8128);

createServer((request, response) => serve(request, response, {
  public: publicDirectory,
  directoryListing: false,
})).listen(port, "127.0.0.1", () => {
  console.log(`Concept Library preview at http://127.0.0.1:${port}/`);
});
