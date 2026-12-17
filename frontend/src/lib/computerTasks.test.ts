import { describe, expect, it } from 'vitest';
import { computerTaskText, computerTaskSummary, nextComputerStep, type ComputerTask } from './computerTasks';

const task: ComputerTask = { id: 'task', conversation_id: 'chat', model: 'local', task: 'Open Firefox',
  state: 'ready', error: '', used_screen: false, steps: [
    { id: 'first', command: 'open "Firefox"', verb: 'open', state: 'done', result: 'Opened Firefox.', policy: 'approve', reason: '' },
    { id: 'second', command: 'press ctrl+l', verb: 'press', state: 'pending', result: '', policy: 'manual', reason: 'Guidance only' },
  ] };

describe('explicit computer task mode', () => {
  it.each(['Computer task: open Firefox', 'computer task open Firefox', 'freefall: open Firefox', 'Bennu, computer task: open Firefox'])('routes %s', (text) => {
    expect(computerTaskText(text)).toBe('open Firefox');
  });
  it.each([
    'Open Firefox',
    'Please open the browser and search for movies',
    'Bennu, go to youtube.com',
    'click the address bar',
    'type hello world',
    'search for movies',
    'google best laptops',
    'search the web for cats',
  ])('auto-routes desktop request %s', (text) => {
    expect(computerTaskText(text)).toBe(text.replace(/^(?:Bennu|Please)\s*,?\s*/i, '').replace(/^please\s+/i, ''));
  });
  it.each([
    'Write code for a computer task manager',
    'How does Freefall work?',
    'How do I open Firefox?',
    'What is the weather?',
    'open source is great',
    'computer task:',
  ])('keeps ordinary Chat: %s', (text) => {
    expect(computerTaskText(text)).toBeNull();
  });
  it('presents only the next sequential step', () => {
    expect(nextComputerStep(task)?.id).toBe('second');
    expect(nextComputerStep({ ...task, state: 'cancelled' })).toBeUndefined();
    expect(nextComputerStep({ ...task, state: 'failed' })).toBeUndefined();
  });
  it('does not mistake clipboard/manual status for completion', () => {
    expect(nextComputerStep({ ...task, steps: [{ ...task.steps[0], state: 'manual' }] })?.id).toBe('first');
  });
  it('keeps action results and verification limitation in Chat', () => {
    const summary = computerTaskSummary(task);
    expect(summary).toContain('Opened Firefox.');
    expect(summary).toContain('Guidance is not automatic desktop control');
    expect(task.steps[1].state).toBe('pending');
  });
});
