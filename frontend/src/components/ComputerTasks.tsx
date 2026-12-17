import { useEffect } from 'react';
import { COMPUTER_TASK_EVENT } from '../lib/computerTasks';
import { runComputerTaskInBackground } from '../lib/computerRunner';

/**
 * Computer tasks stay headless: Chat commands and voice requests run through
 * the approval-gated backend and write their result into the active Chat.
 * No dialog surface is rendered.
 */
export function ComputerTasks() {
  useEffect(() => {
    const launch = (event: Event) => {
      const detailTask = String((event as CustomEvent).detail?.task || '').trim();
      if (!detailTask) return;
      void runComputerTaskInBackground(detailTask);
    };
    window.addEventListener(COMPUTER_TASK_EVENT, launch);
    return () => window.removeEventListener(COMPUTER_TASK_EVENT, launch);
  }, []);

  return null;
}
