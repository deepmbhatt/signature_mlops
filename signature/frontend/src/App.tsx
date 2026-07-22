import { Navigate, Route, Routes } from 'react-router-dom'
import { useAuth } from './auth'
import { Shell, Spinner } from './components'
import { Batch } from './pages/Batch'
import { Dashboard } from './pages/Dashboard'
import { History } from './pages/History'
import { Login } from './pages/Login'
import { People } from './pages/People'
import { PersonDetail } from './pages/PersonDetail'
import { Review } from './pages/Review'
import { Verify } from './pages/Verify'

function Protected() { const auth = useAuth(); if (!auth.ready) return <Spinner />; return auth.signedIn ? <Shell /> : <Navigate to="/login" replace /> }
export default function App() { return <Routes><Route path="/login" element={<Login />} /><Route element={<Protected />}><Route index element={<Dashboard />} /><Route path="people" element={<People />} /><Route path="people/:id" element={<PersonDetail />} /><Route path="verify" element={<Verify />} /><Route path="batch" element={<Batch />} /><Route path="review" element={<Review />} /><Route path="history" element={<History />} /></Route></Routes> }

