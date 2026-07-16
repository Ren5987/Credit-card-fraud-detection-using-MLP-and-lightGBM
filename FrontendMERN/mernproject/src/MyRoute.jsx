import { BrowserRouter, Route, Router, Routes } from 'react-router-dom'
import Homepage from '../pages/Homepage'

const MyRoute = () => {
    return (
        <BrowserRouter>
            <Routes>

                    <Route path='/' element={<Homepage />} />

            </Routes>
        </BrowserRouter>
    )
}

export default MyRoute