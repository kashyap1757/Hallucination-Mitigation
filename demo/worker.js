// Runs the HalluciGuard pipeline off the main thread so the page stays responsive.
import * as T from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2';
import { createGuard } from './pipeline.js';

T.env.allowLocalModels = false; // models come from the Hugging Face Hub, cached by the browser

let guard = null;
self.onmessage = async ({ data }) => {
  try {
    if (data.type === 'load') {
      guard = await createGuard(T, {
        dataUrl: new URL('./data', import.meta.url).href,
        device: data.device, llmDtype: data.llmDtype,
        onProgress: (p) => self.postMessage({ type: 'progress', ...p }),
      });
      self.postMessage({ type: 'ready' });
    } else if (data.type === 'run') {
      const result = await guard.run(data.question, (stage) => self.postMessage({ type: 'stage', stage }));
      self.postMessage({ type: 'result', result });
    }
  } catch (err) {
    self.postMessage({ type: 'error', message: String(err?.message || err) });
  }
};
