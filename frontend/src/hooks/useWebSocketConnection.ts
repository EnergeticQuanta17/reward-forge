import { useState, useEffect, useCallback, useRef } from 'react';
import { useToast } from "@/hooks/use-toast";
import { WebSocketMessage, OutgoingWebSocketMessage } from "@/types/websocket";
import { WEBSOCKET_URL } from "@/lib/backend";

export interface ConnectionState {
  isConnected: boolean;
  isConnecting: boolean;
  error: string | null;
}

const RECONNECT_INTERVAL = 3000;
const MAX_RECONNECT_ATTEMPTS = 5;

export const useWebSocketConnection = (onMessage?: (message: WebSocketMessage) => void) => {
  const [connectionState, setConnectionState] = useState<ConnectionState>({
    isConnected: false,
    isConnecting: false,
    error: null
  });

  const websocketRef = useRef<WebSocket | null>(null);
  const reconnectTimeoutRef = useRef<NodeJS.Timeout | null>(null);
  const reconnectAttemptsRef = useRef(0);
  const sessionIdRef = useRef<string>(`sessionid-${Date.now()}-${Math.random().toString(36).substr(2, 9)}`);
  const { toast } = useToast();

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
    if (connectionState.isConnecting || connectionState.isConnected) {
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
        reconnectAttemptsRef.current = 0;
        
        toast({
          title: "Connected to RLPlayground Backend",
          description: "Ready to start training agents!",
          variant: "default"
        });
      };

      ws.onmessage = (event) => {
        console.log(`[WebSocket ${sessionIdRef.current}] Message received:`, {
          data: event.data,
          timestamp: new Date().toISOString()
        });
        
        try {
          const message: WebSocketMessage = JSON.parse(event.data);
          console.log(`[WebSocket ${sessionIdRef.current}] Parsed message:`, message);
          onMessage?.(message);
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

        // Attempt to reconnect
        if (reconnectAttemptsRef.current < MAX_RECONNECT_ATTEMPTS) {
          reconnectAttemptsRef.current++;
          console.log(`[WebSocket ${sessionIdRef.current}] Scheduling reconnect attempt ${reconnectAttemptsRef.current}/${MAX_RECONNECT_ATTEMPTS} in ${RECONNECT_INTERVAL}ms`);
          reconnectTimeoutRef.current = setTimeout(() => {
            connect();
          }, RECONNECT_INTERVAL);
        } else {
          console.log(`[WebSocket ${sessionIdRef.current}] Max reconnect attempts reached, giving up`);
          toast({
            title: "Connection Failed",
            description: "Unable to connect to RLPlayground backend. Please check if the server is running.",
            variant: "destructive"
          });
        }
      };

      ws.onerror = (error) => {
        console.error(`[WebSocket ${sessionIdRef.current}] Error occurred:`, error, {
          timestamp: new Date().toISOString(),
          readyState: ws.readyState,
          url: ws.url
        });
        setConnectionState(prev => ({
          ...prev,
          error: 'Connection error occurred'
        }));
      };

    } catch (error) {
      console.error(`[WebSocket ${sessionIdRef.current}] Failed to create WebSocket:`, error);
      setConnectionState({
        isConnected: false,
        isConnecting: false,
        error: 'Failed to create WebSocket connection'
      });
    }
  }, [connectionState.isConnecting, connectionState.isConnected, onMessage, toast]);

  const disconnect = useCallback(() => {
    console.log(`[WebSocket ${sessionIdRef.current}] Disconnect called`);
    
    if (reconnectTimeoutRef.current) {
      clearTimeout(reconnectTimeoutRef.current);
      reconnectTimeoutRef.current = null;
      console.log(`[WebSocket ${sessionIdRef.current}] Reconnect timeout cleared`);
    }

    if (websocketRef.current) {
      console.log(`[WebSocket ${sessionIdRef.current}] Closing WebSocket connection`);
      websocketRef.current.close();
      websocketRef.current = null;
    }

    setConnectionState({
      isConnected: false,
      isConnecting: false,
      error: null
    });
  }, []);

  const sendMessage = useCallback((message: OutgoingWebSocketMessage) => {
    console.log(`[WebSocket ${sessionIdRef.current}] Attempting to send message:`, {
      message,
      isConnected: connectionState.isConnected,
      websocketExists: !!websocketRef.current,
      readyState: websocketRef.current?.readyState,
      timestamp: new Date().toISOString()
    });
    
    if (websocketRef.current && connectionState.isConnected) {
      try {
        const messageStr = JSON.stringify(message);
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
      return false;
    }
  }, [connectionState.isConnected, toast]);

  // Auto-connect on mount only if not already connected
  useEffect(() => {
    if (!connectionState.isConnected && !connectionState.isConnecting) {
      console.log(`[WebSocket ${sessionIdRef.current}] Hook mounted, auto-connecting...`);
      connect();
    }
    
    // Don't disconnect on unmount to allow navigation between pages
    // Connection will persist until the browser tab is closed
  }, []);

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      if (reconnectTimeoutRef.current) {
        clearTimeout(reconnectTimeoutRef.current);
      }
    };
  }, []);

  return {
    connectionState,
    connect,
    disconnect,
    sendMessage
  };
};
