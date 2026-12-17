export const COMPUTER_TASK_EVENT = 'bennu-computer-task';

/** Auto-enabled computer tasks: explicit prefixes and clear desktop action requests.
 *  Safe executable steps run automatically in order; guidance still needs the user. */
export function computerTaskText(text: string): string | null {
  const raw = text.trim();
  if (!raw) return null;
  const explicit = raw.match(/^(?:(?:hey|ok(?:ay)?|please|bennu|ultron)\b[\s,]*)*(?:computer task|freefall)\s*[:,-]?\s+(.+)$/is);
  if (explicit) return explicit[1].trim() || null;
  if (/\?\s*$/.test(raw)) return null;
  const cleaned = raw.replace(/^(?:(?:hey|ok(?:ay)?|please|bennu|ultron)\b[\s,]*)+/i, '').trim();
  if (!cleaned) return null;
  if (/^(?:how|what|why|when|where|who|which|whose|is|are|was|were|do|does|did|can i|could i|should|would|will|may)\b/i.test(cleaned)) return null;
  if (/^(?:open source\b|type (?:checking|inference|annotations?|systems?)\b|play (?:a |the )?(?:role|part)\b|write code\b|explain\b|tell me\b)/i.test(cleaned)) return null;
  const action = /^(?:(?:open|launch|start|close|quit|exit|switch to|go to|navigate to|visit|browse to|scroll|click|double[- ]?click|right[- ]?click|drag|move (?:the )?(?:mouse|cursor|pointer)|press (?:the )?key|type|paste|refresh|reload|download|minimize|maximize|focus)\b|search\s+(?:(?:the\s+)?(?:web|google|internet|online|browser)\s+)?(?:for\s+)?\S|google\s+\S)/i;
  return action.test(cleaned) ? cleaned : null;
}

export function openComputerTasks(task = '') {
  window.dispatchEvent(new CustomEvent(COMPUTER_TASK_EVENT, { detail: { task } }));
}

export type ComputerStep = {
  id: string; command: string; verb: string; state: string; result: string;
  policy: 'approve' | 'manual' | 'blocked'; reason: string;
};
export type ComputerTask = {
  id: string; conversation_id: string; model: string; task: string; state: string;
  error: string; used_screen: boolean; steps: ComputerStep[];
};

export function nextComputerStep(task: ComputerTask): ComputerStep | undefined {
  return task.state === 'ready'
    ? task.steps.find((step) => !['done', 'user_done'].includes(step.state))
    : undefined;
}

export function computerTaskSummary(task: ComputerTask): string {
  return `Computer task · ${task.state}\n${task.task}\n\n` +
    task.steps.map((s, i) => `${i + 1}. ${s.command} — ${s.state}${s.result ? `: ${s.result}` : ''}`).join('\n') +
    (task.error ? `\n${task.error}` : '') + '\n\nSafe executable steps run automatically in order. Guidance is not automatic desktop control.';
}
