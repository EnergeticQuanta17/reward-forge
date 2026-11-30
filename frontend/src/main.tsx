import { createRoot } from 'react-dom/client'
import App from './App.tsx'
import './index.css'
import { installAuthFetch } from './lib/auth'
import { StudioThemeProvider } from './components/studio/ThemeProvider.tsx'

installAuthFetch()

createRoot(document.getElementById("root")!).render(
  <StudioThemeProvider>
    <App />
  </StudioThemeProvider>,
);
