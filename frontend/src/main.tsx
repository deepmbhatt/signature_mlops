import React from 'react'
import ReactDOM from 'react-dom/client'
import { BrowserRouter } from 'react-router-dom'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import App from './App'
import { AuthProvider } from './auth'
import './styles.css'

const canonicalOrigin = 'https://signature-mlops.vercel.app'

if (window.location.hostname.endsWith('.vercel.app') && window.location.origin !== canonicalOrigin) {
	window.location.replace(`${canonicalOrigin}${window.location.pathname}${window.location.search}${window.location.hash}`)
}

const client = new QueryClient({ defaultOptions: { queries: { retry: 1, staleTime: 10000 } } })
ReactDOM.createRoot(document.getElementById('root')!).render(<React.StrictMode><QueryClientProvider client={client}><BrowserRouter><AuthProvider><App /></AuthProvider></BrowserRouter></QueryClientProvider></React.StrictMode>)

