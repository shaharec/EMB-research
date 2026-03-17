import { create } from "zustand";
import { persist, createJSONStorage } from "zustand/middleware";

interface CompareState {
  selectedIds: string[];
  toggle: (id: string) => void;
  clear: () => void;
}

export const useCompareStore = create<CompareState>()(
  persist(
    (set) => ({
      selectedIds: [],
      toggle: (id) =>
        set((s) => ({
          selectedIds: s.selectedIds.includes(id)
            ? s.selectedIds.filter((x) => x !== id)
            : [...s.selectedIds, id].slice(-6), // max 6 runs
        })),
      clear: () => set({ selectedIds: [] }),
    }),
    {
      name: "ebm-compare-store",
      storage: createJSONStorage(() => sessionStorage),
    }
  )
);
