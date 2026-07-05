import { GoogleGenAI } from "@google/genai";

const ai = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  httpOptions: { headers: { 'User-Agent': 'aistudio-build' } }
});

async function main() {
  for (let i = 0; i < 4; i++) {
    try {
      console.log(`Request ${i+1}...`);
      await ai.models.generateContent({
        model: 'gemini-3.1-flash-image',
        contents: "draw a red apple"
      });
      console.log(`Request ${i+1} Success!`);
    } catch (e: any) {
      console.log(`Request ${i+1} Error:`, e.status, e.message);
    }
  }
}
main();
