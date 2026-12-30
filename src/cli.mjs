import { readFile } from "node:fs/promises";
import * as readline from "node:readline/promises";
import { stdin as input, stdout as output } from "node:process";
import { ChatOllama, OllamaEmbeddings } from "@langchain/ollama";
import { CHAT_MODEL, DOCUMENT_PATH, EMBEDDING_MODEL } from "./config.mjs";
import { loadOrCreateIndex } from "./indexer.mjs";
import { retrieveChunks } from "./retriever.mjs";

export async function runCli() {
  const model = new ChatOllama({
    model: CHAT_MODEL,
    temperature: 0,
  });

  const embeddings = new OllamaEmbeddings({
    model: EMBEDDING_MODEL,
  });

  const documentText = await readFile(DOCUMENT_PATH, "utf8");
  const index = await loadOrCreateIndex(documentText, embeddings);

  const terminal = readline.createInterface({ input, output });

  console.log("\nAsk questions about the onboarding document.");
  console.log('Type "exit" to quit.\n');

  try {
    while (true) {
      const question = (await terminal.question("You: ")).trim();

      if (question.toLowerCase() === "exit") {
        console.log("Goodbye!");
        break;
      }

      if (question.length === 0) {
        console.log("Please enter a question.\n");
        continue;
      }

      console.log("\nSearching...");

      const relevantChunks = await retrieveChunks(
        index,
        question,
        embeddings
      );

      console.log("\nRetrieved chunks:");

      for (const chunk of relevantChunks) {
        console.log(
          `\n[Chunk ${chunk.index + 1}, similarity: ${chunk.score.toFixed(3)}]`
        );
        console.log(chunk.text);
      }

      const context = relevantChunks
        .map((chunk) => `[Chunk ${chunk.index + 1}]\n${chunk.text}`)
        .join("\n\n");

      const response = await model.invoke([
        [
          "system",
          "Answer the question using only the provided document passages. " +
            "If the passages do not contain the answer, say you don't know.",
        ],
        [
          "human",
          `Document passages:\n${context}\n\nQuestion: ${question}`,
        ],
      ]);

      console.log("\nAssistant:", response.content);
      console.log();
    }
  } finally {
    terminal.close();
  }
}