import { runCli } from "./src/cli.mjs";

runCli().catch((error) => {
  console.error("Something went wrong:", error.message);
  process.exitCode = 1;
});