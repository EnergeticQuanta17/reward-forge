import React, { createContext, useContext, useRef, useState, useEffect, useCallback } from 'react';
import { useToast } from "@/hooks/use-toast";
import { WebSocketMessage, OutgoingWebSocketMessage } from "@/types/websocket";

export interface ConnectionState {
  isConnected: boolean;
  isConnecting: boolean;
  error: string | null;
}

interface WebSocketContextType {
  connectionState: ConnectionState;
  sessionId: string;
  sendMessage: (message: OutgoingWebSocketMessage) => boolean;
  connect: () => void;
  disconnect: () => void;
  forceReconnect: () => void;
  onMessage: (callback: (message: WebSocketMessage) => void) => void;
  offMessage: (callback: (message: WebSocketMessage) => void) => void;
  clearSession: () => void;
  rotateSessionId: () => string;
}

const WebSocketContext = createContext<WebSocketContextType | null>(null);

const WEBSOCKET_URL = import.meta.env.VITE_WS_URL ?? 'ws://localhost:8000/ws';
const INITIAL_RECONNECT_DELAY = 1000; // Start with 1 second
const MAX_RECONNECT_DELAY = 30000; // Cap at 30 seconds
const MAX_RECONNECT_ATTEMPTS = 10; // Increased attempts
const BACKOFF_MULTIPLIER = 1.5; // Exponential backoff multiplier
const SESSION_STORAGE_KEY = 'rl-playground-session-id';

// Global session ID management
const getOrCreateSessionId = (): string => {
  // Try to get existing session from localStorage
  let sessionId = localStorage.getItem(SESSION_STORAGE_KEY);
  
  // Migrate old session ID format to new format
  if (sessionId && sessionId.startsWith('session-')) {
    console.log(`[WebSocket] Migrating old session ID format: ${sessionId}`);
    // Create new session ID using the format: sessionid-{epochtime}-{uuid}
    sessionId = `sessionid-${Date.now()}-${Math.random().toString(36).substr(2, 9)}`;
    localStorage.setItem(SESSION_STORAGE_KEY, sessionId);
    console.log(`[WebSocket] Migrated to new session ID: ${sessionId}`);
  } else if (!sessionId) {
    // Create new session ID using the format: sessionid-{epochtime}-{uuid}
    sessionId = `sessionid-${Date.now()}-${Math.random().toString(36).substr(2, 9)}`;
    localStorage.setItem(SESSION_STORAGE_KEY, sessionId);
    console.log(`[WebSocket] Created new session ID: ${sessionId}`);
  } else {
    console.log(`[WebSocket] Using existing session ID: ${sessionId}`);
  }
  
  return sessionId;
};

export const WebSocketProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [connectionState, setConnectionState] = useState<ConnectionState>({
    isConnected: false,
    isConnecting: false,
    error: null
  });

  const websocketRef = useRef<WebSocket | null>(null);
  const reconnectTimeoutRef = useRef<NodeJS.Timeout | null>(null);
  const reconnectAttemptsRef = useRef(0);
  const reconnectDelayRef = useRef(INITIAL_RECONNECT_DELAY);
  const lastToastTimeRef = useRef(0);
  const messageCallbacksRef = useRef<Set<(message: WebSocketMessage) => void>>(new Set());
  
  // Session ID is created once and persists
  const sessionIdRef = useRef<string>(getOrCreateSessionId());
  // Mirror as state so consumers re-render when the session ID changes
  // (e.g. after rotateSessionId). The ref remains the source of truth for
  // outgoing WS messages; the state keeps React consumers in sync.
  const [sessionId, setSessionIdState] = useState<string>(sessionIdRef.current);
  const { toast } = useToast();

  // Refs to read current connection state inside the stable connect callback
  // without depending on connectionState in the callback deps (which would
  // change the callback identity on every state transition and defeat the
  // reconnect backoff).
  const isConnectingRef = useRef(false);
  const isConnectedRef = useRef(false);

  useEffect(() => {
    isConnectingRef.current = connectionState.isConnecting;
    isConnectedRef.current = connectionState.isConnected;
  }, [connectionState]);

  // Log connection state changes
  useEffect(() => {
    console.log(`[WebSocket ${sessionIdRef.current}] Connection state changed:`, {
      isConnected: connectionState.isConnected,
      isConnecting: connectionState.isConnecting,
      error: connectionState.error,
      timestamp: new Date().toISOString()
    });
  }, [connectionState]);

  const connect = useCallback(() => {
    if (isConnectingRef.current || isConnectedRef.current) {
      console.log(`[WebSocket ${sessionIdRef.current}] Connect called but already connecting/connected`);
      return;
    }

    console.log(`[WebSocket ${sessionIdRef.current}] Attempting to connect to ${WEBSOCKET_URL}...`);
    setConnectionState(prev => ({ ...prev, isConnecting: true, error: null }));

    try {
      const ws = new WebSocket(WEBSOCKET_URL);
      websocketRef.current = ws;
      
      console.log(`[WebSocket ${sessionIdRef.current}] WebSocket instance created`);

      ws.onopen = () => {
        console.log(`[WebSocket ${sessionIdRef.current}] Connection opened successfully`);
        setConnectionState({
          isConnected: true,
          isConnecting: false,
          error: null
        });
        
        // Reset reconnection state on successful connection
        reconnectAttemptsRef.current = 0;
        reconnectDelayRef.current = INITIAL_RECONNECT_DELAY;
        
        // Send session initialization message immediately after connection
        try {
          const initMessage = {
            type: "initialize_session",
            data: { session_id: sessionIdRef.current },
          };
          ws.send(JSON.stringify(initMessage));
          console.log(`[WebSocket ${sessionIdRef.current}] Session initialization message sent`);
        } catch (error) {
          console.error(`[WebSocket ${sessionIdRef.current}] Failed to send session initialization:`, error);
        }
        
        // Show connection success toast only if we had previous connection issues
        // or it's been more than 10 seconds since last toast
        const timeSinceLastToast = Date.now() - lastToastTimeRef.current;
        if (reconnectAttemptsRef.current > 0 || timeSinceLastToast > 10000) {
          toast({
            title: "Connected to RLPlayground Backend",
            description: `Session: ${sessionIdRef.current}`,
            variant: "default"
          });
          lastToastTimeRef.current = Date.now();
        }
      };

      ws.onmessage = (event) => {
        console.log(`[WebSocket ${sessionIdRef.current}] Message received:`, {
          data: event.data,
          timestamp: new Date().toISOString()
        });
        
        try {
          const message: WebSocketMessage = JSON.parse(event.data);
          console.log(`[WebSocket ${sessionIdRef.current}] Parsed message:`, message);
          
          // Handle session_initialized message specially
          if (message.type === 'session_initialized') {
            console.log(`[WebSocket ${sessionIdRef.current}] Session initialized:`, message.data);
            if (message.data.success) {
              toast({
                title: "Session Initialized",
                description: `Session ${message.data.session_id} ${message.data.session_exists ? 'restored' : 'created'}`,
                variant: "default"
              });
            }
          }
          
          // Notify all registered callbacks
          messageCallbacksRef.current.forEach(callback => {
            try {
              callback(message);
            } catch (error) {
              console.error(`[WebSocket ${sessionIdRef.current}] Error in message callback:`, error);
            }
          });
        } catch (error) {
          console.error(`[WebSocket ${sessionIdRef.current}] Failed to parse message:`, error, 'Raw data:', event.data);
        }
      };

      ws.onclose = (event) => {
        console.log(`[WebSocket ${sessionIdRef.current}] Connection closed:`, {
          code: event.code,
          reason: event.reason,
          wasClean: event.wasClean,
          timestamp: new Date().toISOString()
        });
        
        setConnectionState({
          isConnected: false,
          isConnecting: false,
          error: event.reason || 'Connection closed'
        });

        websocketRef.current = null;

        // Attempt to reconnect if not manually disconnected
        if (event.code !== 1000 && reconnectAttemptsRef.current < MAX_RECONNECT_ATTEMPTS) {
          reconnectAttemptsRef.current++;
          
          // Calculate delay with exponential backoff
          const delay = Math.min(
            reconnectDelayRef.current * Math.pow(BACKOFF_MULTIPLIER, reconnectAttemptsRef.current - 1),
            MAX_RECONNECT_DELAY
          );
          
          console.log(`[WebSocket ${sessionIdRef.current}] Scheduling reconnect attempt ${reconnectAttemptsRef.current}/${MAX_RECONNECT_ATTEMPTS} in ${delay}ms`);
          
          reconnectTimeoutRef.current = setTimeout(() => {
            connect();
          }, delay);
        } else if (reconnectAttemptsRef.current >= MAX_RECONNECT_ATTEMPTS) {
          console.log(`[WebSocket ${sessionIdRef.current}] Max reconnect attempts reached, giving up`);
          
          // Only show error toast if we haven't shown one recently (rate limiting)
          const timeSinceLastToast = Date.now() - lastToastTimeRef.current;
          if (timeSinceLastToast > 10000) { // Only show once every 10 seconds
            toast({
              title: "Connection Failed",
              description: "Unable to connect to RLPlayground backend. Please check if the server is running.",
              variant: "destructive",
              duration: 8000 // Show for 8 seconds
            });
            lastToastTimeRef.current = Date.now();
          }
        }
      };

      ws.onerror = (error) => {
        console.error(`[WebSocket ${sessionIdRef.current}] Error occurred:`, error, {
          timestamp: new Date().toISOString(),
          readyState: ws.readyState,
          url: ws.url
        });
        
        // Only update error state if we're not already in an error state
        setConnectionState(prev => {
          if (prev.error) return prev; // Don't update if already in error state
          return {
            ...prev,
            error: 'Connection error occurred'
          };
        });
      };

    } catch (error) {
      console.error(`[WebSocket ${sessionIdRef.current}] Failed to create WebSocket:`, error);
      setConnectionState({
        isConnected: false,
        isConnecting: false,
        error: 'Failed to create WebSocket connection'
      });
      
      // Schedule a reconnection attempt after a longer delay on creation failure
      if (reconnectAttemptsRef.current < MAX_RECONNECT_ATTEMPTS) {
        reconnectAttemptsRef.current++;
        const delay = Math.min(
          reconnectDelayRef.current * Math.pow(BACKOFF_MULTIPLIER, reconnectAttemptsRef.current - 1),
          MAX_RECONNECT_DELAY
        );
        
        console.log(`[WebSocket ${sessionIdRef.current}] Scheduling reconnect after creation failure in ${delay}ms`);
        reconnectTimeoutRef.current = setTimeout(() => {
          connect();
        }, delay);
      }
    }
  }, [toast]); // Stable: does NOT depend on connectionState

  const disconnect = useCallback(() => {
    console.log(`[WebSocket ${sessionIdRef.current}] Disconnect called`);
    
    if (reconnectTimeoutRef.current) {
      clearTimeout(reconnectTimeoutRef.current);
      reconnectTimeoutRef.current = null;
      console.log(`[WebSocket ${sessionIdRef.current}] Reconnect timeout cleared`);
    }

    if (websocketRef.current) {
      console.log(`[WebSocket ${sessionIdRef.current}] Closing WebSocket connection`);
      websocketRef.current.close(1000, 'Manual disconnect'); // Normal closure
      websocketRef.current = null;
    }

    setConnectionState({
      isConnected: false,
      isConnecting: false,
      error: null
    });
  }, []);

  const sendMessage = useCallback((message: OutgoingWebSocketMessage) => {
    // Always include the session ID in outgoing messages
    const messageWithSession = {
      ...message,
      session_id: sessionIdRef.current
    };

    console.log(`[WebSocket ${sessionIdRef.current}] Attempting to send message:`, {
      message: messageWithSession,
      isConnected: connectionState.isConnected,
      websocketExists: !!websocketRef.current,
      readyState: websocketRef.current?.readyState,
      timestamp: new Date().toISOString()
    });
    
    if (websocketRef.current && connectionState.isConnected) {
      try {
        const messageStr = JSON.stringify(messageWithSession);
        websocketRef.current.send(messageStr);
        console.log(`[WebSocket ${sessionIdRef.current}] Message sent successfully:`, messageStr);
        return true;
      } catch (error) {
        console.error(`[WebSocket ${sessionIdRef.current}] Failed to send message:`, error);
        toast({
          title: "Send Failed",
          description: "Failed to send message to backend",
          variant: "destructive"
        });
        return false;
      }
    } else {
      console.warn(`[WebSocket ${sessionIdRef.current}] Cannot send message - not connected or no websocket instance`);
      toast({
        title: "Not Connected",
        description: "Please wait for connection to establish",
        variant: "destructive"
      });
      return false;
    }
  }, [connectionState.isConnected, toast]);

  const onMessage = useCallback((callback: (message: WebSocketMessage) => void) => {
    messageCallbacksRef.current.add(callback);
    console.log(`[WebSocket ${sessionIdRef.current}] Message callback registered, total: ${messageCallbacksRef.current.size}`);
  }, []);

  const offMessage = useCallback((callback: (message: WebSocketMessage) => void) => {
    messageCallbacksRef.current.delete(callback);
    console.log(`[WebSocket ${sessionIdRef.current}] Message callback unregistered, total: ${messageCallbacksRef.current.size}`);
  }, []);

  // Auto-connect on mount (runs once; connect is stable via refs)
  useEffect(() => {
    console.log(`[WebSocket ${sessionIdRef.current}] WebSocketProvider mounted, auto-connecting...`);
    connect();

    // Cleanup on unmount (when user closes tab/refreshes)
    return () => {
      console.log(`[WebSocket ${sessionIdRef.current}] WebSocketProvider unmounting, cleaning up...`);
      if (reconnectTimeoutRef.current) {
        clearTimeout(reconnectTimeoutRef.current);
      }
      // Don't clear session ID - it should persist across refreshes
    };
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Handle browser refresh/close
  useEffect(() => {
    const handleBeforeUnload = () => {
      console.log(`[WebSocket ${sessionIdRef.current}] Browser unloading, keeping session ID for next visit`);
      // Session ID stays in localStorage for next visit
    };

    window.addEventListener('beforeunload', handleBeforeUnload);
    return () => {
      window.removeEventListener('beforeunload', handleBeforeUnload);
    };
  }, []);

  const rotateSessionId = useCallback((): string => {
    const newId = `sessionid-${Date.now()}-${Math.random().toString(36).substr(2, 9)}`;
    sessionIdRef.current = newId;
    localStorage.setItem(SESSION_STORAGE_KEY, newId);
    setSessionIdState(newId);
    console.log(`[WebSocket] Rotated session ID: ${newId}`);
    return newId;
  }, []);

  const clearSession = useCallback(() => {
    console.log(`[WebSocket] Clearing session ${sessionIdRef.current}`);
    localStorage.removeItem(SESSION_STORAGE_KEY);
    // Generate new session ID using the format: sessionid-{epochtime}-{uuid}
    const newId = `sessionid-${Date.now()}-${Math.random().toString(36).substr(2, 9)}`;
    sessionIdRef.current = newId;
    localStorage.setItem(SESSION_STORAGE_KEY, newId);
    setSessionIdState(newId);
    console.log(`[WebSocket] New session ID created: ${newId}`);
  }, []);

  const forceReconnect = useCallback(() => {
    console.log(`[WebSocket ${sessionIdRef.current}] Force reconnect requested`);
    
    // Reset reconnection state
    reconnectAttemptsRef.current = 0;
    reconnectDelayRef.current = INITIAL_RECONNECT_DELAY;
    
    // Disconnect if connected
    if (websocketRef.current) {
      websocketRef.current.close(1000, 'Manual reconnect');
    }
    
    // Clear any pending reconnection
    if (reconnectTimeoutRef.current) {
      clearTimeout(reconnectTimeoutRef.current);
      reconnectTimeoutRef.current = null;
    }
    
    // Start fresh connection after a brief delay
    setTimeout(() => {
      connect();
    }, 500);
  }, [connect]);

  const contextValue: WebSocketContextType = {
    connectionState,
    sessionId: sessionId,              // reactive state, not stale ref
    sendMessage,
    connect,
    disconnect,
    forceReconnect,
    onMessage,
    offMessage,
    clearSession,
    rotateSessionId,
  };

  return (
    <WebSocketContext.Provider value={contextValue}>
      {children}
    </WebSocketContext.Provider>
  );
};

export const useWebSocket = () => {
  const context = useContext(WebSocketContext);
  if (!context) {
    throw new Error('useWebSocket must be used within a WebSocketProvider');
  }
  return context;
};
