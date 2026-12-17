import { describe, expect, it } from 'vitest';
import type { ChatMessage } from '../types';
import { needsDesktopBrain, ownsVoiceReply, spokenVoiceText, voiceHistory, voiceModel } from './voiceChat';

const message = (id: string, role: ChatMessage['role'], content: string): ChatMessage => ({
  id, role, content, timestamp: 1,
});

describe('shared Chat voice context', () => {
  it('keeps recent complete turns without modifying Chat messages', () => {
    const messages = [
      message('1', 'user', 'Build a website'),
      message('2', 'assistant', '```html\n<h1>Hello</h1>\n```'),
      message('3', 'user', 'Make it blue'),
      message('4', 'assistant', '   '),
    ];
    expect(voiceHistory(messages, 2)).toEqual([
      { role: 'assistant', content: '```html\n<h1>Hello</h1>\n```' },
      { role: 'user', content: 'Make it blue' },
    ]);
    expect(messages).toHaveLength(4);
    expect(messages[3].content).toBe('   ');
  });

  it('uses the Chat selection before the default or server model', () => {
    expect(voiceModel('openrouter/chosen', 'local-default', 'server')).toBe('openrouter/chosen');
    expect(voiceModel('', 'local-default', 'server')).toBe('local-default');
    expect(voiceModel('', '', 'server')).toBe('server');
    expect(voiceModel('')).toBe('');
  });

  it('only updates the assistant turn it owns', () => {
    const own = message('own', 'assistant', 'Reply');
    expect(ownsVoiceReply([own], 'own')).toBe(true);
    expect(ownsVoiceReply([own, message('other', 'assistant', '')], 'own')).toBe(false);
    expect(ownsVoiceReply([own, message('user', 'user', 'Next')], 'own')).toBe(false);
    expect(ownsVoiceReply([], 'own')).toBe(false);
  });
});

describe('native voice actions retain confirmation handling', () => {
  it.each([
    'Open Firefox', 'Please read my clipboard', 'Send a message to Sam saying hello',
    'Shut down the laptop', 'Change your name to Bennu', 'Remember that I prefer tea',
    'What is my system status', 'Learn my voice', 'Set volume to 30',
    'Increase volume', 'Resume music', 'Read my screen', 'Enable sentinel mode',
  ])('routes explicit native command: %s', (text) => {
    expect(needsDesktopBrain(text)).toBe(true);
  });

  it.each([
    'Hi', 'Make a simple website', 'Write a Python script', 'Explain how browsers work',
    'What is TypeScript?', 'Can you build a calculator?', 'What does open source mean?',
    'Open source license advice', 'Type inference in TypeScript', 'Play a role in this story',
    'Normal mode',
  ])('keeps ordinary Chat on its selected model: %s', (text) => {
    expect(needsDesktopBrain(text)).toBe(false);
  });

  it('only routes short approvals when the preceding reply is awaiting approval', () => {
    expect(needsDesktopBrain('yes', 'Say yes to confirm, or cancel.')).toBe(true);
    expect(needsDesktopBrain('send it', 'Here is the draft. Say send or cancel.')).toBe(true);
    expect(needsDesktopBrain('cancel', 'About to restart. Confirmation required.')).toBe(true);
    expect(needsDesktopBrain('yes', 'Would you like another example?')).toBe(false);
    expect(needsDesktopBrain('okay')).toBe(false);
  });
});

describe('spoken replies preserve code in Chat without reading it aloud', () => {
  it('removes reasoning and source code while retaining the explanation', () => {
    expect(spokenVoiceText('<think>private reasoning</think>Here is **your site**:\n```html\n<h1>Hello</h1>\n```\n[Open it](https://example.com).'))
      .toBe('Here is your site: The code is saved in this chat. Open it.');
  });

  it('does not read unfinished reasoning or code fences', () => {
    expect(spokenVoiceText('<think>unfinished reasoning')).toBe('');
    expect(spokenVoiceText('Saved below. ```python\nprint(1)')).toBe('Saved below. The code is saved in this chat.');
  });
});
