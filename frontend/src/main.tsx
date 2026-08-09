import { createRoot } from 'react-dom/client'
import App from './App.tsx'
import './index.css'
import { StudioThemeProvider } from './components/studio/ThemeProvider.tsx'

createRoot(document.getElementById("root")!).render(
  <StudioThemeProvider>
    <App />
  </StudioThemeProvider>,
);
