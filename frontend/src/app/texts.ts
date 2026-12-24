import { createContext } from "react"

/** The typed text that is kept with the unsaved edit, so that it survives leaving the form. */
export interface Texts {
  texts: Record<string, string>
  setText: (name: string, text: string | undefined) => void
}

export const TextsContext = createContext<Texts>({ texts: {}, setText: () => {} })
