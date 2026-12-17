import type { ChatMessage } from '../types';

/** Voice is another view of Chat, not a second conversation or model picker. */
export function voiceHistory(messages: ChatMessage[], limit = 12) {
  return messages
    .filter((m) => (m.role === 'user' || m.role === 'assistant') && m.content.trim())
    .slice(-limit)
    .map((m) => ({ role: m.role, content: m.content }));
}

export function voiceModel(selected: string, defaultModel = '', serverModel = '') {
  return selected || defaultModel || serverModel;
}

/** Keep existing native actions/confirmation gates; ordinary questions use Chat. */
export function needsDesktopBrain(text: string, previousReply = '') {
  const said = text.trim().replace(/^(?:(?:please|can you|could you)\s+)+/i, '');
  if (/^(?:open source\b|type (?:checking|inference|annotations?|systems?)\b|play (?:a |the )?(?:role|part)\b)/i.test(said)) return false;
  if (/^(?:yes|yeah|send|send it|approve|confirm|cancel|no|nope|ok|okay|haan|nahi)[.!\s]*$/i.test(said)) {
    return /say yes|say (?:send|cancel)|confirm|approval|send it|draft|about to/i.test(previousReply);
  }
  return /^(?:(?:open|launch|close|quit|lock|restart|reboot|shutdown|shut down|power off|suspend)\b|(?:type|notify|message|send|email|mail|remind|remember|forget|recall)\b|(?:change|set|update|rename) (?:your|the assistant(?:'s)?) name\b|call yourself\b|(?:use|enable|disable|turn on|turn off) (?:sentinel|humanoid)\b|(?:(?:set|increase|decrease|raise|lower|turn up|turn down) (?:the )?(?:volume|brightness)|resume (?:the )?(?:music|playback)|read (?:my |the )?screen)\b|(?:volume|brightness|mute|unmute|play|pause|next track|previous track)\b|(?:check|read|show) (?:(?:my|the) )?(?:email|mail|clipboard|cpu|ram|battery|disk|system)\b|(?:what(?:'s| is)|how(?:'s| is)) (?:(?:my|the) )?(?:system|laptop|computer|pc|clipboard)\b|(?:what did i (?:just )?copy|learn my voice|what do you remember|start a bug bounty)\b)/i.test(said);
}

export function ownsVoiceReply(messages: ChatMessage[], assistantId: string) {
  const last = messages[messages.length - 1];
  return last?.role === 'assistant' && last.id === assistantId;
}

/** Keep complete code in Chat, but don't read source code aloud. */
export function spokenVoiceText(text: string) {
  return text
    .replace(/<think>[\s\S]*?(?:<\/think>|$)/g, '')
    .replace(/```[\s\S]*?(?:```|$)/g, ' The code is saved in this chat. ')
    .replace(/\[(.*?)\]\(.*?\)/g, '$1')
    .replace(/[*_#`>~]/g, '')
    .replace(/\s+/g, ' ')
    .trim();
}
