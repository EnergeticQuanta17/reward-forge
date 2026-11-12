import type { ComponentProps, ReactNode } from "react";
import { ThemeProvider as NextThemeProvider } from "next-themes";

type StudioThemeProviderProps = ComponentProps<typeof NextThemeProvider> & {
  children: ReactNode;
};

export function StudioThemeProvider({ children, ...props }: StudioThemeProviderProps) {
  return (
    <NextThemeProvider
      attribute="class"
      defaultTheme="system"
      enableSystem
      disableTransitionOnChange
      storageKey="rl-studio-theme"
      {...props}
    >
      {children}
    </NextThemeProvider>
  );
}
