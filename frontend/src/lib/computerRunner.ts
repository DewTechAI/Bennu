import { authHeaders, getBase } from './api';
import { generateId, useAppStore } from './store';
import { computerTaskSummary, nextComputerStep, type ComputerTask } from './computerTasks';
import { voiceModel } from './voiceChat';
import { pickSmartModel } from './smartModel';

export async function computerApi(path: string, body?: unknown, signal?: AbortSignal) {
  const response = await fetch(`${getBase()}/v1/computer/${path}`, {
    method: body === undefined ? 'GET' : 'POST',
    signal,
    headers: authHeaders(body === undefined ? {} : { 'Content-Type': 'application/json' }),
    ...(body === undefined ? {} : { body: JSON.stringify(body) }),
  });
  const data = await response.json();
  if (!response.ok) {
    throw new Error(typeof data.detail === 'string' ? data.detail : 'Computer task request failed.');
  }
  return data;
}

export type ComputerRunResult = {
  task?: ComputerTask;
  conversationId?: string;
  summary: string;
  spoken: string;
  error?: string;
};

/** Short sentence the voice bubble can read aloud for a finished/blocked task. */
export function spokenComputerSummary(task: ComputerTask): string {
  const done = task.steps.filter((s) => ['done', 'user_done'].includes(s.state));
  const next = nextComputerStep(task);
  const parts: string[] = [];
  if (task.state === 'failed') {
    parts.push(task.error || 'The computer task failed.');
  } else if (done.length > 0) {
    parts.push(done.map((s) => s.result || s.command).slice(0, 3).join(' '));
  } else if (task.state === 'complete') {
    parts.push('Computer task complete.');
  } else {
    parts.push('Computer task plan is ready.');
  }
  if (next) {
    parts.push(
      next.policy === 'manual' || next.state === 'manual'
        ? `Next guidance step: ${next.command}.`
        : next.policy === 'blocked'
          ? 'The next step is blocked by policy.'
          : `Next step: ${next.command}.`,
    );
  }
  return parts.join(' ').replace(/\s+/g, ' ').trim();
}

/**
 * Headless computer-task runner: plans through the existing approval-gated API
 * and auto-runs only executable steps (open app/URL, copy text). Guidance steps
 * are recorded in Chat for the user and are never injected. No dialog UI.
 */
export async function runComputerTaskInBackground(
  taskText: string,
  options: { conversationId?: string; model?: string; onUpdate?: (task: ComputerTask) => void } = {},
): Promise<ComputerRunResult> {
  const clean = taskText.trim();
  if (!clean) return { summary: '', spoken: '', error: 'Describe a computer task.' };

  const initial = useAppStore.getState();
  let model = options.model || voiceModel(initial.selectedModel, initial.settings.defaultModel, initial.serverInfo?.model);
  if (!model) {
    return { summary: 'Computer task failed: choose a model in Chat first.', spoken: 'Choose a model in Chat first.', error: 'Choose a model in Chat first.' };
  }
  if (initial.settings.smartMode) {
    model = pickSmartModel(clean, initial.models, model).model || model;
  }
  let conversationId = options.conversationId || initial.activeId;
  if (!conversationId) conversationId = useAppStore.getState().createConversation(model);

  const app = useAppStore.getState();
  app.addMessage(conversationId, {
    id: generateId(),
    role: 'user',
    content: `Computer task: ${clean}`,
    timestamp: Date.now(),
  });
  app.addMessage(conversationId, {
    id: generateId(),
    role: 'assistant',
    content: 'Planning computer task…',
    timestamp: Date.now(),
  });
  const update = (message: string) =>
    useAppStore.getState().updateLastAssistant(conversationId, message);
  const updateTask = (task: ComputerTask) => {
    update(computerTaskSummary(task));
    options.onUpdate?.(task);
  };

  try {
    let task: ComputerTask = await computerApi('plan', {
      conversation_id: conversationId,
      model,
      task: clean,
      request_id: crypto.randomUUID(),
    });
    updateTask(task);

    // Auto-adaptive: run executable approve steps in order; guidance waits.
    let guard = 0;
    while (task.state === 'ready' && guard < 16) {
      const step = nextComputerStep(task);
      if (!step || step.state !== 'pending' || step.policy !== 'approve') break;
      guard += 1;
      await new Promise((resolve) => setTimeout(resolve, 250));
      task = await computerApi('step', {
        conversation_id: conversationId,
        task_id: task.id,
        step_id: step.id,
        decision: 'approve',
      });
      updateTask(task);
    }

    return {
      task,
      conversationId,
      summary: computerTaskSummary(task),
      spoken: spokenComputerSummary(task),
    };
  } catch (e: any) {
    const error = e?.message || 'Computer task failed';
    update(`Computer task failed: ${error}`);
    return {
      conversationId,
      summary: `Computer task failed: ${error}`,
      spoken: `Computer task failed. ${error}`,
      error,
    };
  }
}
