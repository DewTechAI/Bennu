import { useLocation } from 'react-router';
import { ChatArea } from '../components/Chat/ChatArea';
import { SystemPanel } from '../components/Chat/SystemPanel';
import { useAppStore } from '../lib/store';

export function ChatPage() {
  const systemPanelOpen = useAppStore((s) => s.systemPanelOpen);
  const location = useLocation();
  // On phones the voice bubble needs the full width; the system panel stays on desktop.
  const voiceOpen = new URLSearchParams(location.search).get('voice') === '1';

  return (
    <div className="flex h-full overflow-hidden">
      <div className="flex-1 min-w-0">
        <ChatArea />
      </div>
      {systemPanelOpen && (
        <div className={voiceOpen ? 'hidden md:flex' : 'flex'}>
          <SystemPanel />
        </div>
      )}
    </div>
  );
}
