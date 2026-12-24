import { useState, type ReactNode } from 'react';
import {
  BarChart3,
  BookOpen,
  Database,
  LayoutDashboard,
  Menu,
  ScanSearch,
  Sprout,
  X,
} from 'lucide-react';

export type NavTab = 'dashboard' | 'analyze' | 'dataset' | 'performance' | 'about';

interface AppShellProps {
  activeTab: NavTab;
  onNavigate: (tab: NavTab) => void;
  modelTrained: boolean;
  totalDatasetCount: number;
  children: ReactNode;
}

const NAV_ITEMS: Array<{ id: NavTab; label: string; icon: typeof LayoutDashboard }> = [
  { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
  { id: 'analyze', label: 'Image Analysis', icon: ScanSearch },
  { id: 'dataset', label: 'Dataset Management', icon: Database },
  { id: 'performance', label: 'Model Performance', icon: BarChart3 },
  { id: 'about', label: 'About Project', icon: BookOpen },
];

const PAGE_TITLES: Record<NavTab, string> = {
  dashboard: 'Operations Overview',
  analyze: 'Arecanut Image Analysis',
  dataset: 'Dataset Management & Audit',
  performance: 'Model Performance & Evaluation',
  about: 'Project Methodology & Architecture',
};

export function AppShell({
  activeTab,
  onNavigate,
  modelTrained,
  totalDatasetCount,
  children,
}: AppShellProps) {
  const [mobileOpen, setMobileOpen] = useState(false);

  const handleSelect = (tab: NavTab) => {
    onNavigate(tab);
    setMobileOpen(false);
  };

  return (
    <div className="min-h-screen flex bg-[#F8FAF8] text-[#111C14]">
      {/* Desktop Sidebar */}
      <aside className="hidden lg:flex lg:flex-col lg:w-64 lg:shrink-0 border-r border-[#DDE5DE] bg-white">
        <div className="h-16 px-5 flex items-center gap-2.5 border-b border-[#E6ECE6]">
          <div className="w-8 h-8 rounded-lg bg-[#14532D] text-white flex items-center justify-center shrink-0">
            <Sprout className="w-4 h-4" />
          </div>
          <span className="text-lg font-bold tracking-tight text-[#111C14] whitespace-nowrap">
            ArecaGrade
          </span>
        </div>

        <nav className="flex-1 px-3 py-5 space-y-1">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => handleSelect(item.id)}
                className={`w-full flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition-colors whitespace-nowrap ${
                  active
                    ? 'bg-[#14532D] text-white'
                    : 'text-[#36493B] hover:bg-[#EFF4EF] hover:text-[#111C14]'
                }`}
              >
                <Icon className="w-4 h-4 shrink-0" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="p-4 border-t border-[#E6ECE6] text-xs text-[#475A4C] space-y-1.5">
          <div className="flex items-center justify-between">
            <span>Classifier</span>
            <span className="font-mono-tabular font-semibold text-[#111C14]">
              {modelTrained ? 'Trained' : 'NOT TRAINED'}
            </span>
          </div>
          <div className="flex items-center justify-between">
            <span>Dataset Records</span>
            <span className="font-mono-tabular font-semibold text-[#111C14]">
              {totalDatasetCount}
            </span>
          </div>
        </div>
      </aside>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div
            className="fixed inset-0 bg-black/40"
            onClick={() => setMobileOpen(false)}
            aria-hidden="true"
          />
          <aside className="relative w-64 max-w-[80vw] bg-white h-full flex flex-col border-r border-[#DDE5DE] z-10">
            <div className="h-16 px-5 flex items-center justify-between border-b border-[#E6ECE6]">
              <div className="flex items-center gap-2.5">
                <div className="w-8 h-8 rounded-lg bg-[#14532D] text-white flex items-center justify-center">
                  <Sprout className="w-4 h-4" />
                </div>
                <span className="text-lg font-bold text-[#111C14]">ArecaGrade</span>
              </div>
              <button
                type="button"
                onClick={() => setMobileOpen(false)}
                className="p-2 text-[#475A4C] hover:text-[#111C14]"
                aria-label="Close navigation menu"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            <nav className="flex-1 px-3 py-4 space-y-1">
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                const active = activeTab === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => handleSelect(item.id)}
                    className={`w-full flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium whitespace-nowrap ${
                      active
                        ? 'bg-[#14532D] text-white'
                        : 'text-[#36493B] hover:bg-[#EFF4EF] hover:text-[#111C14]'
                    }`}
                  >
                    <Icon className="w-4 h-4 shrink-0" />
                    <span>{item.label}</span>
                  </button>
                );
              })}
            </nav>
          </aside>
        </div>
      )}

      {/* Main Content Area */}
      <div className="flex-1 min-w-0 flex flex-col">
        <header className="h-16 bg-white border-b border-[#DDE5DE] px-4 sm:px-8 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileOpen(true)}
              className="lg:hidden p-2 -ml-2 rounded-lg text-[#36493B] hover:bg-[#EFF4EF]"
              aria-label="Open navigation menu"
            >
              <Menu className="w-5 h-5" />
            </button>
            <div className="flex items-center gap-2 text-sm min-w-0">
              <span className="text-[#55695A] hidden sm:inline whitespace-nowrap">ArecaGrade</span>
              <span className="text-[#9AA89D] hidden sm:inline" aria-hidden="true">
                /
              </span>
              <h1 className="text-base sm:text-lg font-semibold text-[#111C14] truncate">
                {PAGE_TITLES[activeTab]}
              </h1>
            </div>
          </div>

          <button
            type="button"
            onClick={() => handleSelect('analyze')}
            className="px-4 py-2 rounded-lg bg-[#14532D] hover:bg-[#166534] text-white text-xs sm:text-sm font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            Analyze Arecanut
          </button>
        </header>

        <main className="flex-1 px-4 sm:px-8 py-6 sm:py-8 max-w-[1280px] w-full mx-auto">
          {children}
        </main>
      </div>
    </div>
  );
}
